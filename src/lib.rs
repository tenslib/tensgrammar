//! # tensgrammar: grammars (GBNF), text that must have a form
//!
//! A grammar says which strings are allowed; generation under one can only produce such a string. This library
//! reads grammars written in GBNF, follows a string (or a model's tokens) through one, and turns a JSON schema into
//! one ([`json_schema`]).
//!
//! ```text
//!   root ::= "{" space pair ("," space pair)* "}"         a grammar: rules of alternates of elements
//!   pair ::= string ":" space value
//!
//!   Grammar::parse(text) -> Grammar -> Matcher: a set of stacks, each "where one reading of the text so far is"
//!        a code point (or a token) advances every stack that allows it and drops the rest;
//!        the text is complete when some stack is empty (root has ended)
//! ```
//!
//! GBNF is a grammar notation for holding a language model's output to a form. This crate reads it as follows.
//!
//! - **The language**: rules `name ::= alternates`, where an alternate is a sequence of literals (`"..."`),
//!   character classes (`[a-z]`, `[^...]`), any character (`.`), rule names, groups (`(...)`), tokens (`<[id]>`,
//!   `<text>`, and `!` before either for any other token), each optionally repeated (`* + ? {m} {m,} {m,n}`).
//!   `#` begins a comment. A rule defined twice keeps its last definition.
//! - **What does not load**: a grammar without a `root` rule, a rule used and not defined, a rule that can begin
//!   with itself (left recursion), groups nested or rules chained more than 256 deep, a repetition count over 2000.
//! - **Repetitions** are written out into rules as they are read.
//! - **Matching**: [`Matcher`], for code points and for a model's tokens, whose text may end inside a UTF-8 sequence.
//!
//! # Example
//!
//! Holding generation to a grammar: mask the logits before each token is drawn, then accept the token drawn.
//!
//! ```
//! use std::sync::Arc;
//! use tensgrammar::{Grammar, Vocabulary};
//!
//! let grammar = Arc::new(Grammar::parse(r#"root ::= "yes" | "no""#, None)?);
//! // A model's vocabulary: each token's text, and the tokens that end its turn (here token 0).
//! let pieces = ["<end>", "y", "es", "no", "maybe"].map(|p| p.as_bytes().to_vec()).to_vec();
//! let vocabulary = Vocabulary::from_pieces(pieces, &[0]);
//!
//! let mut matcher = grammar.matcher();
//! let mut logits = vec![0.0f32; 5];
//! matcher.mask(&vocabulary, &mut logits);
//! let allowed: Vec<bool> = logits.iter().map(|l| l.is_finite()).collect();
//! assert_eq!(allowed, [false, true, false, true, false]); // "y" and "no"
//!
//! matcher.accept(&vocabulary, 1)?; // "y"
//! matcher.accept(&vocabulary, 2)?; // "es"
//! assert!(matcher.complete() && matcher.allows(&vocabulary, 0)); // the turn may end
//! # Ok::<(), tensgrammar::Error>(())
//! ```

// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp: this reads and follows a grammar as that code does (NOTICE.md
// credits it). Rules are kept as it keeps them, a flat list of elements per rule with markers between alternates, so
// that a position is a rule and an index, and the code can be read beside its source.

mod error;
pub mod json_schema;

pub use error::{Error, Result};

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// The most a repetition may count, and the most rules a repeated part times its count may make. A maximum above
/// it is read as no maximum.
// As llama.cpp's `MAX_REPETITION_THRESHOLD`.
const MAX_REPETITION: u64 = 2000;

/// The most elements the repetitions of a grammar may copy, all together: about 32 MiB. The repetition count alone
/// bounds the copies of each part, not their size, so a short grammar could otherwise repeat a long literal into
/// hundreds of megabytes (an 8 KB literal `{2000}` made 16 million elements).
const MAX_COPIED: u64 = 1 << 22;
/// How deep groups may nest and rules chain.
// As llama.cpp's `GRAMMAR_RECURSIVE_LIMIT`.
const RECURSION_LIMIT: u32 = 256;

/// What an element of a rule is.
// As llama.cpp's `llama_gretype`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Kind {
    /// The end of a rule.
    End,
    /// The start of the next alternate of a rule.
    Alt,
    /// A reference to the rule `value`.
    RuleRef,
    /// The code point `value`, the first of a positive set.
    Char,
    /// The code point `value`, the first of a negated set (`[^...]`).
    CharNot,
    /// The upper end of a range whose lower end is the element before.
    CharRngUpper,
    /// One more code point (or range's lower end) of the set the element before belongs to.
    CharAlt,
    /// Any code point (`.`).
    CharAny,
    /// The token `value`.
    Token,
    /// Any token but `value`.
    TokenNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Element {
    kind: Kind,
    value: u32,
}

impl Element {
    fn ends_sequence(self) -> bool {
        matches!(self.kind, Kind::End | Kind::Alt)
    }

    fn is_token(self) -> bool {
        matches!(self.kind, Kind::Token | Kind::TokenNot)
    }
}

/// A place in a grammar: a rule, and an element of it.
type Pos = (u32, u32);
/// One reading of the text so far: the places still to be matched, the next one last.
type Stack = Vec<Pos>;

/// Takes out every stack that came before in `stacks`, keeping the first of each and the order: what checking each
/// stack against those before it gives, in time linear in their number rather than quadratic.
fn keep_first(stacks: &mut Vec<Stack>) {
    if stacks.len() < 2 {
        return;
    }
    let mut seen = std::collections::HashSet::with_capacity(stacks.len());
    stacks.retain(|stack| seen.insert(stack.clone()));
}

/// A grammar, read and checked.
///
/// Matchers share their grammar: [`Grammar::matcher`] and [`Grammar::check`] take it in an [`Arc`], so that many
/// matchers (one for each request being generated, say) can use one grammar without copying it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grammar {
    rules: Vec<Vec<Element>>,
    root: u32,
}

fn refused(detail: impl Into<String>) -> Error {
    Error::Invalid(detail.into())
}

fn not_allowed(detail: String) -> Error {
    Error::NotAllowed(detail)
}

/// The text of a grammar being read: a byte at a time, 0 past the end.
// As llama.cpp's `llama_grammar_parser`.
struct Parser<'a> {
    src: &'a [u8],
    tokenizer: Option<&'a dyn TokenText>,
    symbols: BTreeMap<String, u32>,
    rules: Vec<Vec<Element>>,
    /// The elements repetitions have copied so far ([`MAX_COPIED`]).
    copied: u64,
}

impl Parser<'_> {
    fn at(&self, pos: usize) -> u8 {
        self.src.get(pos).copied().unwrap_or(0)
    }

    /// What is left of the text from `pos`, for an error message.
    fn rest(&self, pos: usize) -> String {
        let rest = String::from_utf8_lossy(&self.src[pos.min(self.src.len())..]);
        rest.chars().take(40).collect()
    }

    fn symbol_id(&mut self, name: &str) -> u32 {
        let next = self.symbols.len() as u32;
        *self.symbols.entry(name.to_string()).or_insert(next)
    }

    /// A rule of its own for a group or a repetition of `base`.
    fn generated_id(&mut self, base: &str) -> u32 {
        let next = self.symbols.len() as u32;
        self.symbols.insert(format!("{base}_{next}"), next);
        next
    }

    /// Defines rule `id`; a later definition of a name replaces an earlier one.
    fn add_rule(&mut self, id: u32, rule: Vec<Element>) {
        if self.rules.len() <= id as usize {
            self.rules.resize(id as usize + 1, Vec::new());
        }
        self.rules[id as usize] = rule;
    }

    /// Spaces, tabs and comments; newlines too where they are allowed.
    fn space(&self, mut pos: usize, newline_ok: bool) -> usize {
        loop {
            match self.at(pos) {
                b' ' | b'\t' => pos += 1,
                b'\r' | b'\n' if newline_ok => pos += 1,
                b'#' => {
                    while !matches!(self.at(pos), 0 | b'\r' | b'\n') {
                        pos += 1;
                    }
                }
                _ => return pos,
            }
        }
    }

    fn is_word(c: u8) -> bool {
        c.is_ascii_alphanumeric() || c == b'-'
    }

    fn name(&self, pos: usize) -> Result<usize> {
        let mut end = pos;
        while Self::is_word(self.at(end)) {
            end += 1;
        }
        if end == pos {
            return Err(refused(format!("expecting a name at {:?}", self.rest(pos))));
        }
        Ok(end)
    }

    fn int(&self, pos: usize) -> Result<(u64, usize)> {
        let mut end = pos;
        while self.at(end).is_ascii_digit() {
            end += 1;
        }
        let digits = std::str::from_utf8(&self.src[pos..end]).unwrap_or("");
        match digits.parse::<u64>() {
            Ok(n) => Ok((n, end)),
            Err(_) => Err(refused(format!("expecting an integer at {:?}", self.rest(pos)))),
        }
    }

    /// The code point of an escape `\xHH`, `\uHHHH` or `\UHHHHHHHH`: exactly `size` hex digits.
    fn hex(&self, pos: usize, size: usize) -> Result<(u32, usize)> {
        let mut value = 0u32;
        for i in 0..size {
            let digit = (self.at(pos + i) as char).to_digit(16);
            let Some(digit) = digit else {
                return Err(refused(format!("expecting {size} hex digits at {:?}", self.rest(pos))));
            };
            value = (value << 4) + digit;
        }
        Ok((value, pos + size))
    }

    /// One character of a literal or a class: an escape, or a UTF-8 code point.
    fn char(&self, pos: usize) -> Result<(u32, usize)> {
        match self.at(pos) {
            0 => Err(refused("the grammar ends inside a literal or a class")),
            b'\\' => match self.at(pos + 1) {
                b'x' => self.hex(pos + 2, 2),
                b'u' => self.hex(pos + 2, 4),
                b'U' => self.hex(pos + 2, 8),
                b't' => Ok((u32::from(b'\t'), pos + 2)),
                b'r' => Ok((u32::from(b'\r'), pos + 2)),
                b'n' => Ok((u32::from(b'\n'), pos + 2)),
                c @ (b'\\' | b'"' | b'[' | b']' | b'-') => Ok((u32::from(c), pos + 2)),
                _ => Err(refused(format!("unknown escape at {:?}", self.rest(pos)))),
            },
            first => {
                // The grammar's text is a str, so the sequence is whole.
                let len = match first {
                    0..0xC0 => 1,
                    0xC0..0xE0 => 2,
                    0xE0..0xF0 => 3,
                    _ => 4,
                };
                let text = std::str::from_utf8(&self.src[pos..(pos + len).min(self.src.len())]);
                let c = text.ok().and_then(|t| t.chars().next());
                c.map(|c| (c as u32, pos + len)).ok_or_else(|| refused("the grammar is not UTF-8"))
            }
        }
    }

    /// `<[id]>`, or `<text>` that the model's tokenizer reads as exactly one token.
    fn token(&self, pos: usize) -> Result<(u32, usize)> {
        if self.at(pos) != b'<' {
            return Err(refused(format!("expecting '<' at {:?}", self.rest(pos))));
        }
        if self.at(pos + 1) == b'[' {
            let (id, end) = self.int(pos + 2)?;
            let id = u32::try_from(id).map_err(|_| refused("a token id is too large"))?;
            if self.at(end) != b']' || self.at(end + 1) != b'>' {
                return Err(refused(format!("expecting ']>' at {:?}", self.rest(end))));
            }
            return Ok((id, end + 2));
        }
        let Some(tokenizer) = self.tokenizer else {
            return Err(refused(format!("no vocabulary to read the token at {:?}", self.rest(pos))));
        };
        let mut end = pos + 1;
        while !matches!(self.at(end), 0 | b'>') {
            end += 1;
        }
        if self.at(end) != b'>' {
            return Err(refused(format!("expecting '>' at {:?}", self.rest(end))));
        }
        let text = String::from_utf8_lossy(&self.src[pos..=end]).into_owned();
        let ids = tokenizer.encode_special(&text).map_err(|why| refused(format!("{text} cannot be read: {why}")))?;
        match ids.as_slice() {
            [id] => Ok((*id, end + 1)),
            _ => Err(refused(format!("{text} is not one token of this model's vocabulary"))),
        }
    }

    fn alternates(&mut self, pos: usize, rule_name: &str, rule_id: u32, nested: bool, depth: u32) -> Result<usize> {
        let mut rule = Vec::new();
        let mut pos = self.sequence(pos, rule_name, &mut rule, nested, depth)?;
        while self.at(pos) == b'|' {
            rule.push(Element { kind: Kind::Alt, value: 0 });
            pos = self.space(pos + 1, true);
            pos = self.sequence(pos, rule_name, &mut rule, nested, depth)?;
        }
        rule.push(Element { kind: Kind::End, value: 0 });
        self.add_rule(rule_id, rule);
        Ok(pos)
    }

    /// The last symbol of `rule` (from `start`), repeated `min` to `max` times (`None`: any number).
    ///
    /// `S{m,n}` is `m` copies of `S` followed by `n - m` optional copies, each nested in the one before; `S{m,}` is
    /// `m` copies followed by a rule that is `S` and itself, or nothing; `*`, `+` and `?` are `{0,}`, `{1,}` and
    /// `{0,1}`.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp handle_repetitions.
    fn repeat(
        &mut self,
        rule: &mut Vec<Element>,
        start: usize,
        rule_name: &str,
        (min, max): (u64, Option<u64>),
        rules_before: &mut u64,
        pos: usize,
    ) -> Result<()> {
        if start == rule.len() {
            return Err(refused(format!("nothing to repeat before {:?}", self.rest(pos))));
        }
        let previous: Vec<Element> = rule[start..].to_vec();
        let total = match max {
            Some(max) if max > 0 => max,
            _ if min > 0 => min,
            _ => 1,
        };
        if *rules_before * total > MAX_REPETITION {
            return Err(refused(
                "a repetition makes more than 2000 rules: fewer repetitions, or a simpler repeated part",
            ));
        }
        // Each copy of the repeated part is `previous.len()` elements, and up to `total` copies are made (a nested
        // optional copy adds three elements of its own).
        self.copied = self.copied.saturating_add((previous.len() as u64 + 3).saturating_mul(total));
        if self.copied > MAX_COPIED {
            return Err(refused(
                "the repetitions copy more than 4194304 elements in all: fewer repetitions, or a shorter repeated part",
            ));
        }
        if min == 0 {
            rule.truncate(start);
        } else {
            for _ in 1..min {
                rule.extend_from_slice(&previous);
            }
        }
        let optional = max.map_or(1, |max| max.saturating_sub(min));
        let mut last = 0u32;
        for i in 0..optional {
            let id = self.generated_id(rule_name);
            let mut repeated = previous.clone();
            if i > 0 || max.is_none() {
                repeated.push(Element { kind: Kind::RuleRef, value: if max.is_none() { id } else { last } });
            }
            repeated.push(Element { kind: Kind::Alt, value: 0 });
            repeated.push(Element { kind: Kind::End, value: 0 });
            self.add_rule(id, repeated);
            last = id;
        }
        if optional > 0 {
            rule.push(Element { kind: Kind::RuleRef, value: last });
        }
        *rules_before *= total;
        Ok(())
    }

    fn sequence(
        &mut self,
        pos: usize,
        rule_name: &str,
        rule: &mut Vec<Element>,
        nested: bool,
        depth: u32,
    ) -> Result<usize> {
        let mut pos = pos;
        let mut last_start = rule.len();
        let mut rules_before = 1u64;
        loop {
            match self.at(pos) {
                b'"' => {
                    pos += 1;
                    (last_start, rules_before) = (rule.len(), 1);
                    while self.at(pos) != b'"' {
                        let (c, next) = self.char(pos)?;
                        pos = next;
                        rule.push(Element { kind: Kind::Char, value: c });
                    }
                    pos = self.space(pos + 1, nested);
                }
                b'[' => {
                    pos += 1;
                    let start_kind = if self.at(pos) == b'^' {
                        pos += 1;
                        Kind::CharNot
                    } else {
                        Kind::Char
                    };
                    (last_start, rules_before) = (rule.len(), 1);
                    while self.at(pos) != b']' {
                        let (c, next) = self.char(pos)?;
                        pos = next;
                        let kind = if last_start < rule.len() { Kind::CharAlt } else { start_kind };
                        rule.push(Element { kind, value: c });
                        // A '-' just before ']' is a plain character, not a range.
                        if self.at(pos) == b'-' && self.at(pos + 1) != b']' {
                            let (upper, next) = self.char(pos + 1)?;
                            pos = next;
                            rule.push(Element { kind: Kind::CharRngUpper, value: upper });
                        }
                    }
                    pos = self.space(pos + 1, nested);
                }
                b'<' | b'!' => {
                    let negated = self.at(pos) == b'!';
                    let (id, end) = self.token(pos + usize::from(negated))?;
                    (last_start, rules_before) = (rule.len(), 1);
                    rule.push(Element { kind: if negated { Kind::TokenNot } else { Kind::Token }, value: id });
                    pos = self.space(end, nested);
                }
                c if Self::is_word(c) => {
                    let end = self.name(pos)?;
                    let name = String::from_utf8_lossy(&self.src[pos..end]).into_owned();
                    let id = self.symbol_id(&name);
                    pos = self.space(end, nested);
                    (last_start, rules_before) = (rule.len(), 1);
                    rule.push(Element { kind: Kind::RuleRef, value: id });
                }
                b'(' => {
                    if depth >= RECURSION_LIMIT {
                        return Err(refused("groups are nested more than 256 deep"));
                    }
                    pos = self.space(pos + 1, true);
                    let before = self.symbols.len();
                    let id = self.generated_id(rule_name);
                    pos = self.alternates(pos, rule_name, id, true, depth + 1)?;
                    rules_before = ((self.symbols.len() - before) as u64).max(1);
                    last_start = rule.len();
                    rule.push(Element { kind: Kind::RuleRef, value: id });
                    if self.at(pos) != b')' {
                        return Err(refused(format!("expecting ')' at {:?}", self.rest(pos))));
                    }
                    pos = self.space(pos + 1, nested);
                }
                b'.' => {
                    (last_start, rules_before) = (rule.len(), 1);
                    rule.push(Element { kind: Kind::CharAny, value: 0 });
                    pos = self.space(pos + 1, nested);
                }
                c @ (b'*' | b'+' | b'?') => {
                    pos = self.space(pos + 1, nested);
                    let (min, max) = match c {
                        b'*' => (0, None),
                        b'+' => (1, None),
                        _ => (0, Some(1)),
                    };
                    self.repeat(rule, last_start, rule_name, (min, max), &mut rules_before, pos)?;
                }
                b'{' => {
                    pos = self.space(pos + 1, nested);
                    let (min, end) = self.int(pos)?;
                    pos = self.space(end, nested);
                    let mut max = None;
                    match self.at(pos) {
                        b'}' => {
                            max = Some(min);
                            pos = self.space(pos + 1, nested);
                        }
                        b',' => {
                            pos = self.space(pos + 1, nested);
                            if self.at(pos).is_ascii_digit() {
                                let (n, end) = self.int(pos)?;
                                max = Some(n);
                                pos = self.space(end, nested);
                            }
                            if self.at(pos) != b'}' {
                                return Err(refused(format!("expecting '}}' at {:?}", self.rest(pos))));
                            }
                            pos = self.space(pos + 1, nested);
                        }
                        _ => return Err(refused(format!("expecting ',' at {:?}", self.rest(pos)))),
                    }
                    if min > MAX_REPETITION {
                        return Err(refused("more than 2000 repetitions"));
                    }
                    // A maximum above 2000 is read as no maximum.
                    let max = max.filter(|&max| max <= MAX_REPETITION);
                    self.repeat(rule, last_start, rule_name, (min, max), &mut rules_before, pos)?;
                }
                _ => return Ok(pos),
            }
        }
    }

    fn rule(&mut self, pos: usize) -> Result<usize> {
        let name_end = self.name(pos)?;
        let name = String::from_utf8_lossy(&self.src[pos..name_end]).into_owned();
        let id = self.symbol_id(&name);
        let pos = self.space(name_end, false);
        if &self.src[pos.min(self.src.len())..(pos + 3).min(self.src.len())] != b"::=" {
            return Err(refused(format!("expecting ::= at {:?}", self.rest(pos))));
        }
        let pos = self.space(pos + 3, true);
        let mut pos = self.alternates(pos, &name, id, false, 0)?;
        match self.at(pos) {
            b'\r' => pos += if self.at(pos + 1) == b'\n' { 2 } else { 1 },
            b'\n' => pos += 1,
            0 => {}
            _ => return Err(refused(format!("expecting a newline or the end at {:?}", self.rest(pos)))),
        }
        Ok(self.space(pos, true))
    }
}

/// What reads the tokens a grammar writes as text (`<text>`): a model's tokenizer.
pub trait TokenText {
    /// The token ids of `text`, with the texts of special tokens read as those tokens and no BOS or EOS added.
    ///
    /// # Errors
    ///
    /// When the text cannot be tokenised: a message saying why, which the grammar's error then quotes.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/common.cpp common_tokenize(..., false, true).
    fn encode_special(&self, text: &str) -> std::result::Result<Vec<u32>, String>;
}

impl Grammar {
    /// Reads `text` as a grammar whose start rule is `root`. `tokenizer` reads the tokens a grammar writes as
    /// text (`<text>`); without one, such a grammar does not load.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for text that is not a grammar, or one that does not load (see the crate's documentation).
    pub fn parse(text: &str, tokenizer: Option<&dyn TokenText>) -> Result<Grammar> {
        let mut parser =
            Parser { src: text.as_bytes(), tokenizer, symbols: BTreeMap::new(), rules: Vec::new(), copied: 0 };
        let mut pos = parser.space(0, true);
        while parser.at(pos) != 0 {
            pos = parser.rule(pos)?;
        }
        let Parser { symbols, mut rules, .. } = parser;
        rules.resize(symbols.len(), Vec::new());
        let name_of =
            |id: u32| symbols.iter().find(|(_, v)| **v == id).map_or("?", |(name, _)| name.as_str()).to_string();
        // A grammar does not load with a rule used and not defined, without a rule `root`, or with a rule that can
        // begin with itself (llama.cpp's checks in `llama_grammar_parser::parse` and `llama_grammar_init_impl`).
        for (id, rule) in rules.iter().enumerate() {
            if rule.is_empty() {
                return Err(refused(format!("the rule {} is used and not defined", name_of(id as u32))));
            }
        }
        let Some(&root) = symbols.get("root") else {
            return Err(refused("the grammar has no rule named root"));
        };
        let grammar = Grammar { rules, root };
        let n = grammar.rules.len();
        let (mut visited, mut in_progress, mut may_be_empty) = (vec![false; n], vec![false; n], vec![false; n]);
        for id in 0..n {
            if !visited[id] && grammar.left_recursive(id, &mut visited, &mut in_progress, &mut may_be_empty, 0)? {
                return Err(refused(format!(
                    "the rule {} is left-recursive: it can begin with itself",
                    name_of(id as u32)
                )));
            }
        }
        Ok(grammar)
    }

    /// The grammar of the JSON texts a JSON schema allows ([`json_schema::convert`]), and what of the schema it
    /// does not hold a text to (the conversion's warnings).
    ///
    /// # Errors
    ///
    /// [`Error::Schema`] for a schema that cannot be read or converted, or whose grammar cannot be loaded (it asks
    /// for more than a grammar may hold: thousands of repetitions, rules chained too deep).
    pub fn from_json_schema(schema: &serde_json::Value) -> Result<(Grammar, Vec<String>)> {
        let converted = json_schema::convert(schema)?;
        let grammar = Grammar::parse(&converted.gbnf, None).map_err(|e| {
            Error::Schema(format!("the grammar made from the JSON schema cannot be used: {}", e.message()))
        })?;
        Ok((grammar, converted.warnings))
    }

    /// Whether rule `id` can reach itself at its own leftmost place, through rules that may be empty.
    fn left_recursive(
        &self,
        id: usize,
        visited: &mut [bool],
        in_progress: &mut [bool],
        may_be_empty: &mut [bool],
        depth: u32,
    ) -> Result<bool> {
        if in_progress[id] {
            return Ok(true);
        }
        // A rule looked through already is not left recursive (it would have been refused), and whether it may be
        // empty is known. Without this a grammar of a few lines that each name the next twice takes time
        // exponential in its length (llama.cpp's check has the same flaw).
        if visited[id] {
            return Ok(false);
        }
        if depth > RECURSION_LIMIT {
            return Err(refused("rules are chained more than 256 levels deep"));
        }
        in_progress[id] = true;
        let rule = &self.rules[id];
        // An alternate with nothing in it: the rule may be empty.
        let mut at_start = true;
        for element in rule {
            if element.ends_sequence() {
                if at_start {
                    may_be_empty[id] = true;
                    break;
                }
                at_start = true;
            } else {
                at_start = false;
            }
        }
        // The leftmost rule of each alternate, and the next while those before it may be empty.
        let mut leftmost = true;
        for element in rule {
            if element.kind == Kind::RuleRef && leftmost {
                let next = element.value as usize;
                if self.left_recursive(next, visited, in_progress, may_be_empty, depth + 1)? {
                    return Ok(true);
                }
                if !may_be_empty[next] {
                    leftmost = false;
                }
            } else {
                leftmost = element.ends_sequence();
            }
        }
        in_progress[id] = false;
        visited[id] = true;
        Ok(false)
    }

    /// Whether the grammar has token elements (`<[id]>`, `<text>`): a token may then be taken by its id.
    fn token_elements(&self) -> bool {
        self.rules.iter().flatten().any(|element| element.is_token())
    }

    fn element(&self, (rule, index): Pos) -> Element {
        self.rules[rule as usize][index as usize]
    }

    /// Whether the character set starting at `pos` holds `c`, and the place after the set.
    fn match_char(&self, pos: Pos, c: u32) -> (bool, Pos) {
        let first = self.element(pos);
        let positive = matches!(first.kind, Kind::Char | Kind::CharAny);
        let mut found = false;
        let (rule, mut index) = pos;
        loop {
            let element = self.element((rule, index));
            let next = self.element((rule, index + 1));
            if next.kind == Kind::CharRngUpper {
                found |= element.value <= c && c <= next.value;
                index += 2;
            } else if element.kind == Kind::CharAny {
                found = true;
                index += 1;
            } else {
                found |= element.value == c;
                index += 1;
            }
            if self.element((rule, index)).kind != Kind::CharAlt {
                break;
            }
        }
        (found == positive, (rule, index))
    }

    /// Whether some completion of an unfinished UTF-8 sequence could be in the character set at `pos`.
    ///
    /// The code points the sequence could still become form a range. A set holds the sequence when the range
    /// overlaps it; a negated set, only when the range holds nothing it excludes, so a beginning that could become
    /// an excluded character is refused even when it could also become an allowed one.
    // As llama.cpp's `llama_grammar_match_partial_char`.
    fn match_partial(&self, pos: Pos, partial: Partial) -> bool {
        let first = self.element(pos);
        let positive = matches!(first.kind, Kind::Char | Kind::CharAny);
        // An invalid sequence, or a 7-bit character written in two bytes.
        if partial.remaining < 0 || (partial.remaining == 1 && partial.value < 2) {
            return false;
        }
        let shift = partial.remaining as u32 * 6;
        let mut low = partial.value << shift;
        let high = low | ((1u32 << shift) - 1);
        if low == 0 {
            match partial.remaining {
                2 => low = 1 << 11,
                3 => low = 1 << 16,
                _ => {}
            }
        }
        let (rule, mut index) = pos;
        loop {
            let element = self.element((rule, index));
            let next = self.element((rule, index + 1));
            if next.kind == Kind::CharRngUpper {
                if element.value <= high && low <= next.value {
                    return positive;
                }
                index += 2;
            } else if element.kind == Kind::CharAny {
                return true;
            } else {
                if low <= element.value && element.value <= high {
                    return positive;
                }
                index += 1;
            }
            if self.element((rule, index)).kind != Kind::CharAlt {
                break;
            }
        }
        !positive
    }

    /// The stacks `stack` stands for once its top is a terminal (a character set or a token) or it is empty:
    /// every alternate of every rule on the way is followed. Added to `out`, which may then hold a stack more than
    /// once: [`keep_first`] takes the copies out when the set is complete.
    fn advance(&self, stack: Stack, out: &mut Vec<Stack>) {
        let mut todo = vec![stack];
        let mut seen: BTreeSet<Stack> = BTreeSet::new();
        while let Some(current) = todo.pop() {
            if !seen.insert(current.clone()) {
                continue;
            }
            let Some(&top) = current.last() else {
                out.push(current);
                continue;
            };
            let element = self.element(top);
            if element.kind != Kind::RuleRef {
                out.push(current);
                continue;
            }
            let after = (top.0, top.1 + 1);
            let rule = element.value;
            let mut index = 0u32;
            loop {
                let mut next = current[..current.len() - 1].to_vec();
                if !self.element(after).ends_sequence() {
                    next.push(after);
                }
                if !self.element((rule, index)).ends_sequence() {
                    next.push((rule, index));
                }
                todo.push(next);
                while !self.element((rule, index)).ends_sequence() {
                    index += 1;
                }
                if self.element((rule, index)).kind == Kind::Alt {
                    index += 1;
                } else {
                    break;
                }
            }
        }
    }

    /// The stacks after `stack` takes the code point `c`, added to `out`; none when it does not allow it.
    fn accept_char(&self, stack: &Stack, c: u32, out: &mut Vec<Stack>) {
        let Some(&top) = stack.last() else { return };
        if self.element(top).is_token() {
            return;
        }
        let (matched, after) = self.match_char(top, c);
        if matched {
            let mut next = stack[..stack.len() - 1].to_vec();
            if !self.element(after).ends_sequence() {
                next.push(after);
            }
            self.advance(next, out);
        }
    }

    /// A matcher at the start of the grammar.
    pub fn matcher(self: &Arc<Self>) -> Matcher {
        let mut stacks = Vec::new();
        // Each alternate of root is a way to begin.
        let mut index = 0u32;
        loop {
            let mut stack = Vec::new();
            if !self.element((self.root, index)).ends_sequence() {
                stack.push((self.root, index));
            }
            self.advance(stack, &mut stacks);
            while !self.element((self.root, index)).ends_sequence() {
                index += 1;
            }
            if self.element((self.root, index)).kind == Kind::Alt {
                index += 1;
            } else {
                break;
            }
        }
        keep_first(&mut stacks);
        Matcher { grammar: Arc::clone(self), stacks, partial: Partial::default(), tried: Tried::default() }
    }

    /// Whether `text` is a whole match of the grammar; if not, the code point where no reading could go on, or
    /// the text's length in code points when it ended before the grammar could.
    ///
    /// # Errors
    ///
    /// The position, as above.
    pub fn check(self: &Arc<Self>, text: &str) -> std::result::Result<(), usize> {
        let mut matcher = self.matcher();
        for (i, c) in text.chars().enumerate() {
            matcher.accept_code_point(c as u32);
            if matcher.stacks.is_empty() {
                return Err(i);
            }
        }
        if matcher.complete() { Ok(()) } else { Err(text.chars().count()) }
    }
}

/// A UTF-8 sequence cut off at the end of a token's text: the bits read so far, and the bytes still to come (-1
/// for bytes that are not UTF-8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Partial {
    value: u32,
    remaining: i32,
}

/// The code points of `bytes`, which continue `partial`, and the sequence left unfinished at their end. Bytes
/// that are not UTF-8 give no code points and a `remaining` below 0; the text ends at a zero byte, as a C string
/// does.
// As llama.cpp's `decode_utf8`.
fn decode(bytes: &[u8], partial: Partial) -> (Vec<u32>, Partial) {
    // The bytes after its first that a sequence has, by the high four bits of the first; -1 for a continuation
    // byte where a first byte should be.
    const FOLLOWING: [i32; 16] = [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 1, 1, 2, 3];
    let bytes = bytes.split(|&b| b == 0).next().unwrap_or(&[]);
    let mut code_points = Vec::with_capacity(bytes.len());
    let (mut value, mut remaining) = (partial.value, partial.remaining);
    let mut pos = 0;
    while pos < bytes.len() && remaining > 0 {
        let byte = bytes[pos];
        if byte >> 6 != 2 {
            return (Vec::new(), Partial { value: 0, remaining: -1 });
        }
        value = (value << 6) + u32::from(byte & 0x3F);
        pos += 1;
        remaining -= 1;
    }
    if partial.remaining > 0 && remaining == 0 {
        code_points.push(value);
    }
    while pos < bytes.len() {
        let first = bytes[pos];
        remaining = FOLLOWING[usize::from(first >> 4)];
        if remaining < 0 {
            return (Vec::new(), Partial { value: 0, remaining });
        }
        value = u32::from(first) & ((1u32 << (7 - remaining)) - 1);
        pos += 1;
        while pos < bytes.len() && remaining > 0 {
            value = (value << 6) + u32::from(bytes[pos] & 0x3F);
            pos += 1;
            remaining -= 1;
        }
        if remaining == 0 {
            code_points.push(value);
        }
    }
    (code_points, Partial { value, remaining })
}

/// A model's vocabulary as a grammar sees it: the text of each token (its "piece", special tokens as their text),
/// and which tokens end a generation.
#[derive(Debug)]
pub struct Vocabulary {
    pieces: Vec<Vec<u8>>,
    /// Each piece's code points and unfinished end when it follows whole characters, which is nearly always.
    decoded: Vec<(Vec<u32>, Partial)>,
    end_of_generation: Vec<bool>,
    /// A number of its own, by which a matcher knows the vocabulary its kept masks were made for.
    id: u64,
    /// The tokens whose text is whole code points (nearly all; not those that end the generation, which are in
    /// `others`), in the order of their code points, each with how
    /// many of its first code points it shares with the one before: tokens that begin alike lie together, so a mask
    /// follows a shared beginning once, and passes over all of them at once where the grammar refuses it.
    sorted: Vec<(u32, u16)>,
    /// The code points of the tokens of `sorted`, one after another in that order (read in order by a mask, where
    /// each token's own list would be a jump through memory), and where each token's begin: one more entry than
    /// tokens, the last being the end.
    flat: Vec<u32>,
    starts: Vec<u32>,
    /// The first code point of each token of `sorted`: in order, so that the tokens beginning with a class of
    /// code points the grammar refuses are passed over by a search, not one by one.
    firsts: Vec<u32>,
    /// The other tokens that can be allowed, tried one by one: those that end the generation, and those whose text
    /// ends inside a UTF-8 sequence.
    others: Vec<u32>,
}

impl Vocabulary {
    /// A vocabulary of these pieces (each token's text as the model writes it, special tokens as their text), token
    /// 0 first, where the tokens `end_of_generation` end the model's turn. Make it once from the model's tokenizer:
    /// building it decodes every piece.
    pub fn from_pieces(pieces: Vec<Vec<u8>>, end_of_generation: &[u32]) -> Vocabulary {
        let decoded = pieces.iter().map(|piece| decode(piece, Partial::default())).collect();
        let mut ends = vec![false; pieces.len()];
        for &id in end_of_generation {
            if let Some(end) = ends.get_mut(id as usize) {
                *end = true;
            }
        }
        let decoded: Vec<(Vec<u32>, Partial)> = decoded;
        let (mut sorted, mut others) = (Vec::new(), Vec::new());
        for (id, (_, tail)) in decoded.iter().enumerate() {
            let piece = &pieces[id];
            if ends[id] {
                others.push(id as u32);
            } else if piece.is_empty() || piece[0] == 0 || tail.remaining < 0 {
                // Never allowed.
            } else if tail.remaining > 0 {
                others.push(id as u32);
            } else {
                sorted.push(id as u32);
            }
        }
        sorted.sort_unstable_by(|&a, &b| decoded[a as usize].0.cmp(&decoded[b as usize].0).then(a.cmp(&b)));
        let mut before: &[u32] = &[];
        let (mut flat, mut starts, mut firsts) = (Vec::new(), vec![0u32], Vec::new());
        let sorted = sorted
            .into_iter()
            .map(|id| {
                let code_points = decoded[id as usize].0.as_slice();
                let shared = code_points.iter().zip(before).take_while(|(a, b)| a == b).count();
                before = code_points;
                flat.extend_from_slice(code_points);
                starts.push(flat.len() as u32);
                firsts.push(code_points.first().copied().unwrap_or(0));
                (id, shared.min(usize::from(u16::MAX)) as u16)
            })
            .collect();
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Vocabulary { pieces, decoded, end_of_generation: ends, id, sorted, flat, starts, firsts, others }
    }

    /// The text of token `id`; empty for an id outside the vocabulary.
    pub fn piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }

    fn ends_generation(&self, id: u32) -> bool {
        self.end_of_generation.get(id as usize).copied().unwrap_or(false)
    }
}

/// The sets of stacks reached from a matcher's own by the code points of tokens tried, so that a vocabulary's
/// tokens, which share their beginnings, are each followed in a few look-ups ([`Matcher::mask`]).
///
/// It is kept as the matcher moves on: the set of stacks after a token is very often a set already numbered
/// (inside a JSON string, every text leads back to one of a few sets), and its steps are then known already. So a
/// reply's later tokens are masked from the table the earlier ones filled.
// DECISION: kept across accepted tokens, and dropped whole when it passes `MAX_STATES` sets (a grammar that keeps
// reaching new sets, such as one that counts) or `MAX_PLACES` places in their stacks (one whose stacks keep
// growing). It was dropped at every token before 0.2.1, so each token of a reply
// paid for the vocabulary again.
#[derive(Debug, Clone, Default)]
struct Tried {
    /// The sets met, by number. Empty until a token is first tried.
    states: Vec<State>,
    /// The number of the matcher's own set, when `states` is not empty.
    current: u32,
    /// The whole vocabulary's mask at a set, a bit a token (set: allowed), once it has been worked out there: by the
    /// set's number, with the number of logits it was made for. For the vocabulary numbered `vocabulary`.
    masks: HashMap<u32, (usize, Box<[u64]>)>,
    vocabulary: u64,
    /// The number of each set, its stacks in order: the same set reached by other text is the same state (inside
    /// a JSON string, every text leads to one of a few sets).
    numbers: HashMap<Vec<Stack>, u32>,
    /// How many places the stacks of all the sets hold together: what the table's size grows with.
    places: usize,
}

impl Tried {
    /// Numbers the set `stacks` (sorted), which is new, as `state`.
    fn add(&mut self, stacks: Vec<Stack>, state: State) -> u32 {
        let number = self.states.len() as u32;
        self.places += stacks.iter().map(|stack| stack.len() + 1).sum::<usize>();
        self.numbers.insert(stacks, number);
        self.states.push(state);
        number
    }
}

#[derive(Debug, Clone)]
struct State {
    stacks: Vec<Stack>,
    /// Whether a stack's top is a token element: such a stack goes by a token's id, not its text.
    token_tops: bool,
    /// Where the code points fall into classes that this set cannot tell apart: the first code point of each class,
    /// in order, the first being 0. The character sets at the tops of the stacks begin and end only at these, so
    /// two code points of one class are taken, or refused, by the same stacks.
    // DECISION: steps are kept by class, not by code point. A vocabulary has tens of thousands of distinct code
    // points and a set of stacks tells apart a handful of classes (inside a JSON string: the quote, the backslash,
    // the control characters, the rest), so each set is asked a handful of questions, not one for each character.
    // By code point (before 0.2.1), the first mask at a set cost 2.5 to 40 ms for 150,000 tokens.
    bounds: Vec<u32>,
    /// The state after a code point of each class, once worked out: [`UNKNOWN`] before, [`DEAD`] for none.
    next: Vec<u32>,
}

/// No stack is left.
const DEAD: u32 = u32::MAX;
/// A step not worked out yet.
const UNKNOWN: u32 = u32::MAX - 1;

/// The most sets of stacks a matcher keeps from one accepted token to the next: with more, it starts its table again
/// when it moves on. (One mask can number more than this before then.)
const MAX_STATES: usize = 4096;
/// The most places the kept sets' stacks may hold together (each a few bytes, held twice): a grammar whose stacks
/// grow with the text, such as nested arrays a model keeps opening, has few sets but large ones.
const MAX_PLACES: usize = 1 << 17;
/// The most masks a matcher keeps (each a bit a token: 19 KB for a vocabulary of 150,000).
const MAX_MASKS: usize = 512;

/// Where a text is in a grammar: every reading of what has come so far (a set of stacks), and the UTF-8 sequence a
/// token's text left unfinished.
#[derive(Debug)]
pub struct Matcher {
    grammar: Arc<Grammar>,
    stacks: Vec<Stack>,
    partial: Partial,
    tried: Tried,
}

/// A copy is at the same place in the grammar. It starts without what the original has worked out about tokens
/// (its table of states and kept masks, which can be megabytes), so a copy is cheap to make: to try a token on,
/// for example.
impl Clone for Matcher {
    fn clone(&self) -> Self {
        Matcher {
            grammar: Arc::clone(&self.grammar),
            stacks: self.stacks.clone(),
            partial: self.partial,
            tried: Tried::default(),
        }
    }
}

impl Matcher {
    /// Whether the text so far is a whole match: generation may end here, and only here.
    ///
    /// Some reading has come to the end of `root`: a token that ends the generation is allowed only then.
    pub fn complete(&self) -> bool {
        self.stacks.iter().any(Vec::is_empty)
    }

    /// The text that every continuation of what has come so far begins with, at most `most` characters: the
    /// characters the grammar leaves no choice about, such as a JSON schema's keys and punctuation or the fixed parts
    /// of a tool call. Empty where the next character is free, where the text could end here, after an unfinished
    /// UTF-8 sequence, or where a reading's next element is a token. The matcher is not changed.
    ///
    /// A program can propose this text's tokens for a model to check, as it would a draft model's: they are what the
    /// grammar would make it write anyway.
    #[must_use]
    pub fn forced(&self, most: usize) -> String {
        let mut out = String::new();
        let mut walk = self.clone();
        while out.chars().count() < most {
            match walk.next_chars().as_deref() {
                Some(&[c]) => {
                    walk.accept_code_point(c as u32);
                    out.push(c);
                }
                _ => break,
            }
        }
        out
    }

    /// The characters the text can go on with, when each reading's next element is a set of single characters: a
    /// few to choose between, in order and once each (`{` then a space or `"`, as a JSON schema's grammar allows).
    /// `None` where a reading may take a range, a negated set or any character, where the text could end here, after
    /// an unfinished UTF-8 sequence, or where a reading's next element is a token. The matcher is not changed.
    #[must_use]
    pub fn next_chars(&self) -> Option<Vec<char>> {
        if self.partial.remaining != 0 || self.stacks.is_empty() {
            return None;
        }
        let mut out: Vec<char> = Vec::new();
        for stack in &self.stacks {
            let &top = stack.last()?;
            let (rule, mut index) = top;
            if !matches!(self.grammar.element(top).kind, Kind::Char) {
                return None;
            }
            // Each element of the set: single characters only.
            loop {
                let element = self.grammar.element((rule, index));
                if self.grammar.element((rule, index + 1)).kind == Kind::CharRngUpper {
                    return None;
                }
                let c = char::from_u32(element.value)?;
                if !out.contains(&c) {
                    out.push(c);
                }
                index += 1;
                if self.grammar.element((rule, index)).kind != Kind::CharAlt {
                    break;
                }
            }
        }
        out.sort_unstable();
        Some(out)
    }

    /// Takes `text` character by character: text the grammar begins with that is already written, such as the part
    /// of a reply that the prompt holds.
    ///
    /// # Errors
    ///
    /// [`Error::NotAllowed`] when the grammar does not begin with `text`. The matcher may then have taken part of
    /// `text`, and has no readings left.
    pub fn accept_text(&mut self, text: &str) -> Result<()> {
        for c in text.chars() {
            self.accept_code_point(c as u32);
            if self.stacks.is_empty() {
                return Err(not_allowed(format!("the grammar does not begin with {text:?}")));
            }
        }
        Ok(())
    }

    /// Takes the code point `c`: the readings that allow it go on, the others are dropped. When none allows it, the
    /// matcher is left with no readings: [`Matcher::complete`] is false and nothing is allowed from then on.
    pub fn accept_code_point(&mut self, c: u32) {
        let mut next = Vec::with_capacity(self.stacks.len());
        for stack in &self.stacks {
            self.grammar.accept_char(stack, c, &mut next);
        }
        keep_first(&mut next);
        self.stacks = next;
        self.moved();
    }

    /// The matcher's set of stacks has changed: finds its number among the sets tried, or gives it one.
    fn moved(&mut self) {
        if self.tried.states.is_empty() {
            return;
        }
        if self.tried.states.len() > MAX_STATES || self.tried.places > MAX_PLACES {
            self.tried = Tried::default();
            return;
        }
        let mut own = self.stacks.clone();
        own.sort_unstable();
        self.tried.current = match self.tried.numbers.get(&own) {
            Some(&number) => number,
            None => {
                let state = self.state(own.clone());
                self.tried.add(own, state)
            }
        };
    }

    fn state(&self, stacks: Vec<Stack>) -> State {
        let token_tops = stacks.iter().any(|s| s.last().is_some_and(|&top| self.grammar.element(top).is_token()));
        // The ends of every character set at the top of a stack: a single character c is the class c..c+1, a range
        // lo-hi the class lo..hi+1 (the walk over a set's elements is `Grammar::match_char`'s).
        let mut bounds = vec![0u32];
        for &(rule, start) in stacks.iter().filter_map(|stack| stack.last()) {
            if self.grammar.element((rule, start)).is_token() {
                continue;
            }
            let mut index = start;
            loop {
                let element = self.grammar.element((rule, index));
                let after = self.grammar.element((rule, index + 1));
                if after.kind == Kind::CharRngUpper {
                    bounds.extend([element.value, after.value.saturating_add(1)]);
                    index += 2;
                } else {
                    if element.kind != Kind::CharAny {
                        bounds.extend([element.value, element.value.saturating_add(1)]);
                    }
                    index += 1;
                }
                if self.grammar.element((rule, index)).kind != Kind::CharAlt {
                    break;
                }
            }
        }
        bounds.sort_unstable();
        bounds.dedup();
        let next = vec![UNKNOWN; bounds.len()];
        State { stacks, token_tops, bounds, next }
    }

    /// Gives the matcher's own set of stacks its number, the first time a token is tried.
    fn number_own(&mut self) {
        if self.tried.states.is_empty() {
            let mut own = self.stacks.clone();
            own.sort_unstable();
            let state = self.state(own.clone());
            self.tried.current = self.tried.add(own, state);
        }
    }

    /// The state after `state` takes the code point `c`.
    fn step(&mut self, state: u32, c: u32) -> u32 {
        self.step_in_class(state, c).0
    }

    /// [`Matcher::step`], and where the class of `c` at `state` ends: the first code point after it (2^32 for the
    /// last class). Every code point from `c` up to there steps to the same state.
    fn step_in_class(&mut self, state: u32, c: u32) -> (u32, u64) {
        let at = &self.tried.states[state as usize];
        // The class of `c`: the last that begins at or before it (the first begins at 0).
        let class = at.bounds.partition_point(|&bound| bound <= c) - 1;
        let class_end = at.bounds.get(class + 1).map_or(1 << 32, |&bound| u64::from(bound));
        if at.next[class] != UNKNOWN {
            return (at.next[class], class_end);
        }
        let mut stacks = Vec::new();
        for stack in &self.tried.states[state as usize].stacks {
            self.grammar.accept_char(stack, c, &mut stacks);
        }
        stacks.sort_unstable();
        stacks.dedup();
        let next = match self.tried.numbers.get(&stacks) {
            _ if stacks.is_empty() => DEAD,
            Some(&number) => number,
            None => {
                let state = self.state(stacks.clone());
                self.tried.add(stacks, state)
            }
        };
        self.tried.states[state as usize].next[class] = next;
        (next, class_end)
    }

    /// Whether the token `id` of `vocabulary` may come next.
    ///
    /// A token that ends the generation may come only when the text so far is complete. A token whose text is empty
    /// or begins with a zero byte may not come. Any other may when some reading takes each whole code point of its
    /// text in turn and then, if the text ends inside a UTF-8 sequence, is at a character set that some completion
    /// of the sequence could be in. A reading that comes to its end before the text does refuses the token. A token
    /// element takes a token by its id, whatever its text, where the token begins; a reading that comes to a token
    /// element partway through a token's text refuses it, as [`Matcher::accept`] does.
    ///
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp llama_grammar_reject_candidates narrows the candidates
    // stack by stack; this follows each token through the set of stacks, which keeps the same tokens: a token is kept
    // when some chain of stacks takes it, either way.
    pub fn allows(&mut self, vocabulary: &Vocabulary, id: u32) -> bool {
        if vocabulary.ends_generation(id) {
            return self.complete();
        }
        // A token element at the top of a reading takes the token by its id, whatever its text (even none).
        self.number_own();
        let at = &self.tried.states[self.tried.current as usize];
        if at.token_tops && at.stacks.iter().any(|stack| self.token_top_takes(stack, id)) {
            return true;
        }
        let piece = vocabulary.piece(id);
        if piece.is_empty() || piece[0] == 0 {
            return false;
        }
        let continued;
        let (code_points, tail) = if self.partial.remaining == 0 {
            let (code_points, tail) = &vocabulary.decoded[id as usize];
            (code_points.as_slice(), *tail)
        } else {
            continued = decode(piece, self.partial);
            (continued.0.as_slice(), continued.1)
        };
        let mut state = self.tried.current;
        for &c in code_points {
            state = self.step(state, c);
            if state == DEAD {
                return false;
            }
        }
        let stacks = &self.tried.states[state as usize].stacks;
        if tail.remaining == 0 {
            return !stacks.is_empty();
        }
        stacks.iter().any(|stack| {
            stack
                .last()
                .is_some_and(|&top| !self.grammar.element(top).is_token() && self.grammar.match_partial(top, tail))
        })
    }

    /// Whether the top of `stack` is a token element that takes the token `id`.
    fn token_top_takes(&self, stack: &Stack, id: u32) -> bool {
        stack.last().is_some_and(|&top| {
            let element = self.grammar.element(top);
            element.is_token() && (element.kind == Kind::Token) == (element.value == id)
        })
    }

    /// Sets the logit of every token that may not come next to negative infinity (`logits[id]` is token `id`'s).
    ///
    /// The same answers as [`Matcher::allows`], for the whole vocabulary at once.
    ///
    /// The mask of a set of readings is kept, so a matcher that comes back to a set it has masked before (every
    /// position inside a string is the same few sets) answers from what it kept.
    pub fn mask(&mut self, vocabulary: &Vocabulary, logits: &mut [f32]) {
        // A mask is a function of the set of readings and the vocabulary alone, unless a UTF-8 sequence is
        // unfinished (the tokens' code points then depend on it too): then it is not kept. Nor is it once
        // `MAX_MASKS` are held.
        let keep = self.partial.remaining == 0;
        if keep {
            if self.tried.vocabulary != vocabulary.id {
                self.tried.masks.clear();
                self.tried.vocabulary = vocabulary.id;
            }
            if let Some((made_for, bits)) = self.tried.masks.get(&self.tried.current)
                && !self.tried.states.is_empty()
                && *made_for == logits.len()
            {
                for (id, logit) in logits.iter_mut().enumerate() {
                    if bits[id / 64] >> (id % 64) & 1 == 0 {
                        *logit = f32::NEG_INFINITY;
                    }
                }
                return;
            }
        }
        let mut bits = vec![0u64; logits.len().div_ceil(64)].into_boxed_slice();
        if self.partial.remaining != 0 || self.grammar.token_elements() {
            // The tokens' code points depend on the unfinished sequence, or a token may be taken by its id: each
            // token is tried on its own.
            for id in 0..logits.len() {
                if self.allows(vocabulary, id as u32) {
                    bits[id / 64] |= 1 << (id % 64);
                }
            }
        } else {
            // The tokens in the order of their code points. `states[d]` is the state after the first `d` code
            // points of the token at hand; a token keeps those of the code points it shares with the one before.
            // Where a code point is refused (`dead`: its place in the token), every token that shares the
            // beginning up to and including it is refused with it, without being looked at.
            self.number_own();
            let mut states = vec![self.tried.current];
            let mut dead: Option<usize> = None;
            let mut index = 0;
            while index < vocabulary.sorted.len() {
                let (id, shared) = vocabulary.sorted[index];
                let shared = usize::from(shared);
                if let Some(at) = dead {
                    if shared > at {
                        index += 1;
                        continue;
                    }
                    dead = None;
                }
                states.truncate(shared + 1);
                let (from, to) = (vocabulary.starts[index] as usize, vocabulary.starts[index + 1] as usize);
                for (place, &c) in vocabulary.flat[from..to].iter().enumerate().skip(shared) {
                    let (next, class_end) = self.step_in_class(states[place], c);
                    if next == DEAD {
                        dead = Some(place);
                        if place == 0 {
                            // Every token that begins with a code point of this class is refused: on to the first
                            // that begins with a later one.
                            let later =
                                vocabulary.firsts[index..].partition_point(|&first| u64::from(first) < class_end);
                            index += later.max(1) - 1;
                        }
                        break;
                    }
                    states.push(next);
                }
                if dead.is_none() && (id as usize) < logits.len() {
                    bits[id as usize / 64] |= 1 << (id % 64);
                }
                index += 1;
            }
            for &id in &vocabulary.others {
                if (id as usize) < logits.len() && self.allows(vocabulary, id) {
                    bits[id as usize / 64] |= 1 << (id % 64);
                }
            }
        }
        for (id, logit) in logits.iter_mut().enumerate() {
            if bits[id / 64] >> (id % 64) & 1 == 0 {
                *logit = f32::NEG_INFINITY;
            }
        }
        // The matcher's set has a number by now (`tried.current`) unless no token was followed at all.
        if keep && !self.tried.states.is_empty() && self.tried.masks.len() < MAX_MASKS {
            self.tried.masks.insert(self.tried.current, (logits.len(), bits));
        }
    }

    /// Takes the token `id` of `vocabulary`. A token that ends the generation changes nothing.
    ///
    /// The token's text is decoded as UTF-8, continuing a sequence the last token left unfinished. A reading at a
    /// token element goes on when the id is the one it names (or, after `!`, is not); a reading at a character set
    /// goes on through the text's whole code points one by one, every alternate followed. Readings that cannot go
    /// on are dropped, and those that become the same are kept once. A sequence the text leaves unfinished waits
    /// for the next token.
    ///
    /// # Errors
    ///
    /// [`Error::NotAllowed`] when no reading takes the token, or the token ends the generation where the text is
    /// not complete. The matcher is then left with no readings (nothing is allowed); to try a token without that
    /// risk, try it on a clone ([`Matcher`] is `Clone`).
    ///
    /// The two answers differ in one place: a token whose text is empty, or holds no whole code point (a lone
    /// byte that is not UTF-8), is taken here without the matcher moving, though [`Matcher::allows`] refuses it
    /// (unless a token element takes it by its id, which both do).
    // llama.cpp's two answers differ in the same place.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp llama_grammar_accept_token.
    pub fn accept(&mut self, vocabulary: &Vocabulary, id: u32) -> Result<()> {
        if vocabulary.ends_generation(id) {
            return if self.complete() {
                Ok(())
            } else {
                let piece = String::from_utf8_lossy(vocabulary.piece(id)).into_owned();
                Err(not_allowed(format!("the token {id} ({piece:?}) does not fit the grammar")))
            };
        }
        self.accept_piece(id, vocabulary.piece(id))
    }

    /// Takes the token `id` with `piece` as its text. Usually `piece` is the token's whole text; it is the end of it
    /// where the grammar's text begins partway through a token (when generation is held to the grammar only from a
    /// word the model writes, and that word ends inside a token).
    ///
    /// # Errors
    ///
    /// As [`Matcher::accept`].
    pub fn accept_piece(&mut self, id: u32, piece: &[u8]) -> Result<()> {
        let unfit =
            || not_allowed(format!("the token {id} ({:?}) does not fit the grammar", String::from_utf8_lossy(piece)));
        let (code_points, tail) = decode(piece, self.partial);
        let mut next: Vec<Stack> = Vec::with_capacity(self.stacks.len());
        // Whether some reading took the token as text: only then is an unfinished UTF-8 sequence at its end carried
        // to the next token. A token that token elements alone take by its id leaves no text behind.
        let mut read_as_text = false;
        for stack in &self.stacks {
            let Some(&top) = stack.last() else { continue };
            if self.grammar.element(top).is_token() {
                if self.token_top_takes(stack, id) {
                    let mut after = stack[..stack.len() - 1].to_vec();
                    if !self.grammar.element((top.0, top.1 + 1)).ends_sequence() {
                        after.push((top.0, top.1 + 1));
                    }
                    self.grammar.advance(after, &mut next);
                }
                continue;
            }
            let mut current = vec![stack.clone()];
            for &c in &code_points {
                let mut advanced = Vec::new();
                for stack in &current {
                    self.grammar.accept_char(stack, c, &mut advanced);
                }
                keep_first(&mut advanced);
                current = advanced;
                if current.is_empty() {
                    break;
                }
            }
            read_as_text |= !current.is_empty();
            next.extend(current);
        }
        keep_first(&mut next);
        self.stacks = next;
        self.partial = if read_as_text { tail } else { Partial::default() };
        self.moved();
        if self.stacks.is_empty() { Err(unfit()) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grammar(text: &str) -> Arc<Grammar> {
        Arc::new(Grammar::parse(text, None).unwrap())
    }

    /// What does not load says why.
    // The limits are llama.cpp's.
    #[test]
    fn grammars_that_do_not_load_say_why() {
        let why = |text: &str| Grammar::parse(text, None).unwrap_err().to_string();
        assert!(why("start ::= \"a\"").contains("no rule named root"));
        assert!(why("root ::= missing").contains("missing is used and not defined"));
        assert!(why("root ::= root \"a\" | \"a\"").contains("left-recursive"));
        assert!(
            why("root ::= a\na ::= b \"x\"\nb ::= | a").contains("left-recursive"),
            "through a rule that may be empty"
        );
        assert!(why("root ::= \"\\q\"").contains("unknown escape"));
        assert!(why("root ::= \"\\x4\"").contains("hex digits"));
        assert!(why("root ::= \"a\"{2001}").contains("2000"));
        assert!(why("root ::= [a-z]{50}{50}").contains("2000"));
        // A long literal repeated 2000 times would copy 16 million elements; the copies have a budget of their own.
        let long = format!("root ::= \"{}\"{{2000}}", "x".repeat(8192));
        let started = std::time::Instant::now();
        assert!(why(&long).contains("4194304"), "{}", why(&long));
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        // A string of a JSON schema's longest kind stays well inside it.
        assert!(Grammar::parse("root ::= [^\"]{0,2000}", None).is_ok());
        assert!(why("root ::= <think>").contains("no vocabulary"));
        assert!(why("root ::= \"a\" )").contains("expecting a newline"));
        assert!(why("root ::= *").contains("nothing to repeat"));
        // A maximum above 2000 is no maximum; a later definition replaces an earlier one.
        assert!(grammar("root ::= \"a\"{1,5000}").check(&"a".repeat(3000)).is_ok());
        assert!(grammar("root ::= x\nx ::= \"1\"\nx ::= \"2\"").check("2").is_ok());
        assert!(grammar("root ::= x\nx ::= \"1\"\nx ::= \"2\"").check("1").is_err());
    }

    /// The text a grammar leaves no choice about: up to a free character, a place where the text may end, or a
    /// choice between readings; and through a JSON schema's fixed keys and punctuation.
    #[test]
    fn forced_text_is_what_every_reading_writes() {
        let g = grammar("root ::= \"hello \" (\"world\" | \"there\") \"!\"");
        let mut m = g.matcher();
        assert_eq!(m.forced(100), "hello ");
        assert_eq!(m.forced(3), "hel");
        m.accept_text("hello w").unwrap();
        assert_eq!(m.forced(100), "orld!", "the reading chosen, to the end");
        m.accept_text("orld!").unwrap();
        assert_eq!(m.forced(100), "", "the text may end here");
        // A shared start of two alternatives is forced; their difference is not.
        let g = grammar("root ::= \"ab\" (\"cd\" | \"ce\")");
        assert_eq!(g.matcher().forced(100), "abc");
        // A range, a negated set or any character is a choice.
        assert_eq!(grammar("root ::= \"x\" [a-z]").matcher().forced(100), "x");
        assert_eq!(grammar("root ::= \"x\" [^a] \"y\"").matcher().forced(100), "x");
        assert_eq!(grammar("root ::= \"x\" . \"y\"").matcher().forced(100), "x");
        assert_eq!(grammar("root ::= \"x\" [ab]").matcher().forced(100), "x");
        // An optional part: the text may skip it, so nothing past it is forced.
        assert_eq!(grammar("root ::= \"a\" \"b\"? \"c\"").matcher().forced(100), "a");
        // A schema with two required properties in order: its keys and punctuation, up to each value.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"location": {"type": "string"}, "unit": {"enum": ["celsius", "fahrenheit"]}},
            "required": ["location", "unit"],
            "additionalProperties": false
        });
        let g = Arc::new(Grammar::from_json_schema(&schema).unwrap().0);
        let mut m = g.matcher();
        // The schema's grammar allows a space after the brace: a choice of two, then the key forced.
        assert_eq!(m.forced(100), "{");
        m.accept_text("{").unwrap();
        assert_eq!(m.next_chars(), Some(vec!['\n', ' ', '"']));
        m.accept_text(" ").unwrap();
        // White space may come before the colon too.
        assert_eq!(m.forced(100), "\"location\"");
        m.accept_text("\"location\": \"Paris\"").unwrap();
        assert!(m.next_chars().is_some_and(|c| c.contains(&',')), "{:?}", m.next_chars());
        m.accept_text(", ").unwrap();
        assert_eq!(m.forced(100), "\"unit\"");
        m.accept_text("\"unit\": ").unwrap();
        assert_eq!(m.forced(100), "\"", "the enum's two values share their quote");
        assert_eq!(grammar("root ::= [a-z]").matcher().next_chars(), None, "a range");
    }

    /// A model's tokens: whole code points, ones cut inside a UTF-8 sequence, token elements, and the end.
    #[test]
    fn tokens_are_followed_through_a_grammar() {
        // "\u{e9}" is C3 A9; "\u{1f600}" is F0 9F 98 80.
        let pieces: [&[u8]; 20] = [
            b"</s>",
            b"ca",
            b"caf",
            b"cab",
            b"",
            b"\0x",
            b"caf\xC3",
            b"caf\xF0",
            b"caf\xFF",
            b"\xA9 ",
            b"x",
            b"\xF0\x9F",
            "😀".as_bytes(),
            b"a",
            b"\x98\x80X",
            b"anything",
            b"Y",
            b"!",
            b"!!",
            b"\xA9",
        ];
        let v = Vocabulary::from_pieces(pieces.iter().map(|p| p.to_vec()).collect(), &[0]);
        let id = |piece: &[u8]| pieces.iter().position(|p| *p == piece).unwrap() as u32;
        let g = grammar("root ::= \"caf\" [à-ÿ] \" \" [^a-z]+ <[15]> !<[10]> \"!\"");
        let mut m = g.matcher();
        let allowed =
            |m: &mut Matcher| -> Vec<&[u8]> { pieces.iter().copied().filter(|p| m.allows(&v, id(p))).collect() };
        // The class's first byte may end a piece; a byte that leads nowhere in the class, or is not UTF-8, may not.
        // Not the empty piece, nor one that starts with a zero byte, nor the end of the generation.
        assert_eq!(allowed(&mut m), [&b"ca"[..], b"caf", b"caf\xC3"]);
        m.accept(&v, id(b"caf\xC3")).unwrap();
        assert_eq!(allowed(&mut m), [&b"\xA9 "[..], b"\xA9"]);
        m.accept(&v, id(b"\xA9 ")).unwrap();
        // A negated class takes an unfinished sequence when none of its completions is excluded.
        assert_eq!(allowed(&mut m), [&b"\xF0\x9F"[..], "😀".as_bytes(), b"Y", b"!", b"!!"]);
        m.accept(&v, id(b"\xF0\x9F")).unwrap();
        m.accept(&v, id(b"\x98\x80X")).unwrap();
        // The token element goes by id, whatever the text; or more of the class.
        assert_eq!(allowed(&mut m), [&b"\xF0\x9F"[..], "😀".as_bytes(), b"anything", b"Y", b"!", b"!!"]);
        m.accept(&v, id(b"anything")).unwrap();
        // Any token but number 10 ("x"), and not the end: the grammar is not complete.
        assert!(!m.allows(&v, id(b"x")) && m.allows(&v, id(b"cab")) && !m.allows(&v, 0) && !m.complete());
        m.accept(&v, id(b"cab")).unwrap();
        assert_eq!(allowed(&mut m), [&b"!"[..]]);
        m.accept(&v, id(b"!")).unwrap();
        // Root has ended: only the end of the generation may come.
        assert!(m.complete());
        assert_eq!(allowed(&mut m), [&b"</s>"[..]]);
        assert!(m.clone().accept(&v, id(b"x")).is_err() && m.accept(&v, 0).is_ok());
        // The mask is the same answers, over the vocabulary.
        let mut m = g.matcher();
        let mut logits = vec![1.0f32; pieces.len() + 1];
        m.mask(&v, &mut logits);
        let kept: Vec<usize> = (0..logits.len()).filter(|&i| logits[i] == 1.0).collect();
        assert_eq!(kept, [1, 2, 6]);
        assert!(logits.iter().all(|&l| l == 1.0 || l == f32::NEG_INFINITY));
    }

    /// Where a grammar has token elements, `allows` and `accept` give the same answer for every token at every step
    /// (but for the one documented difference, a text with no whole code point). A token whose text goes on past a
    /// token element is refused by both: the element takes whole tokens only, where they begin.
    #[test]
    fn allows_and_accept_agree_at_token_elements() {
        let pieces: Vec<&[u8]> = vec![b"</s>", b"x", b"xy", b"y", b"z", b"tok", b"x\xC3", b"\xA9", b"zz", b"yz"];
        let v = Vocabulary::from_pieces(pieces.iter().map(|p| p.to_vec()).collect(), &[0]);
        for text in
            ["root ::= \"x\" !<[5]> \"z\"", "root ::= \"x\" <[5]> \"z\"", "root ::= (\"x\" | <[3]>) !<[1]>* \"z\""]
        {
            let g = grammar(text);
            // Follow every token that is allowed, two steps deep, checking each answer on the way.
            let mut todo = vec![(g.matcher(), 0, Vec::<u32>::new())];
            while let Some((mut m, depth, path)) = todo.pop() {
                for id in 0..pieces.len() as u32 {
                    let allowed = m.allows(&v, id);
                    let mut taken = m.clone();
                    let accepted = taken.accept(&v, id).is_ok();
                    // What allows lets through, accept must take (a server samples from the mask). Where the text
                    // decodes cleanly in the matcher's state (whole code points, nothing left unfinished), the two
                    // answers are the same.
                    let name = String::from_utf8_lossy(pieces[id as usize]);
                    assert!(!allowed || accepted, "{text}: after {path:?}, token {id} {name:?} allowed, refused");
                    let (code_points, tail) = decode(pieces[id as usize], m.partial);
                    if id == 0 || (!code_points.is_empty() && tail.remaining == 0) {
                        assert_eq!(allowed, accepted, "{text}: after {path:?}, token {id} {name:?}");
                    }
                    if accepted && depth < 2 && id != 0 {
                        todo.push((taken, depth + 1, [path.clone(), vec![id]].concat()));
                    }
                }
            }
        }
        // The case that used to differ: "xy" goes on past the token element after "x".
        let g = grammar("root ::= \"x\" !<[5]> \"z\"");
        let mut m = g.matcher();
        assert!(!m.allows(&v, 2) && m.clone().accept(&v, 2).is_err());
        m.accept(&v, 1).unwrap();
        assert!(m.allows(&v, 2) && !m.allows(&v, 5));
    }
}
