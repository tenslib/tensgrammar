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
//! GBNF is the grammar language of llama.cpp. A grammar or schema written for llama.cpp allows the same text and the
//! same tokens here.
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
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

/// The most a repetition may count, and the most rules a repeated part times its count may make (llama.cpp's
/// `MAX_REPETITION_THRESHOLD`). A maximum above it is read as no maximum.
const MAX_REPETITION: u64 = 2000;
/// How deep groups may nest and rules chain (llama.cpp's `GRAMMAR_RECURSIVE_LIMIT`).
const RECURSION_LIMIT: u32 = 256;

/// What an element of a rule is (llama.cpp's `llama_gretype`).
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

/// The text of a grammar being read (llama.cpp's `llama_grammar_parser`): a byte at a time, 0 past the end.
struct Parser<'a> {
    src: &'a [u8],
    tokenizer: Option<&'a dyn TokenText>,
    symbols: BTreeMap<String, u32>,
    rules: Vec<Vec<Element>>,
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
        let mut parser = Parser { src: text.as_bytes(), tokenizer, symbols: BTreeMap::new(), rules: Vec::new() };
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
    /// [`Error::Schema`] for a schema that cannot be read or converted.
    pub fn from_json_schema(schema: &serde_json::Value) -> Result<(Grammar, Vec<String>)> {
        let converted = json_schema::convert(schema)?;
        Ok((Grammar::parse(&converted.gbnf, None)?, converted.warnings))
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
    /// an excluded character is refused even when it could also become an allowed one (llama.cpp's
    /// `llama_grammar_match_partial_char`).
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
    /// every alternate of every rule on the way is followed. Added to `out`, without duplicates.
    fn advance(&self, stack: Stack, out: &mut Vec<Stack>) {
        let mut todo = vec![stack];
        let mut seen: BTreeSet<Stack> = BTreeSet::new();
        while let Some(current) = todo.pop() {
            if !seen.insert(current.clone()) {
                continue;
            }
            let Some(&top) = current.last() else {
                if !out.contains(&current) {
                    out.push(current);
                }
                continue;
            };
            let element = self.element(top);
            if element.kind != Kind::RuleRef {
                if !out.contains(&current) {
                    out.push(current);
                }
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

/// The code points of `bytes`, which continue `partial`, and the sequence left unfinished at their end.
/// (llama.cpp's `decode_utf8`: bytes that are not UTF-8 give no code points and a `remaining` below 0; the text
/// ends at a zero byte, as a C string does.)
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
        Vocabulary { pieces, decoded, end_of_generation: ends }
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
#[derive(Debug, Clone, Default)]
struct Tried {
    /// Number 0 is the matcher's own set.
    states: Vec<State>,
    /// The number of each set, its stacks in order: the same set reached by other text is the same state (inside
    /// a JSON string, every text leads to one of a few sets).
    numbers: HashMap<Vec<Stack>, u32>,
    /// A state and a code point (the state in the high half) to the state after it, or [`DEAD`].
    steps: HashMap<u64, u32, BuildHasherDefault<Mixed>>,
}

/// A hasher for [`Tried::steps`], whose keys are single numbers: a multiplication, where the standard hasher's
/// care against chosen keys cost most of the time of masking a vocabulary (1 million look-ups for 150,000 tokens).
#[derive(Debug, Clone, Copy, Default)]
struct Mixed(u64);

impl Hasher for Mixed {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

#[derive(Debug, Clone)]
struct State {
    stacks: Vec<Stack>,
    /// Whether a stack's top is a token element: such a stack goes by a token's id, not its text.
    token_tops: bool,
}

/// No stack is left.
const DEAD: u32 = u32::MAX;

/// Where a text is in a grammar: every reading of what has come so far (a set of stacks), and the UTF-8 sequence a
/// token's text left unfinished.
#[derive(Debug, Clone)]
pub struct Matcher {
    grammar: Arc<Grammar>,
    stacks: Vec<Stack>,
    partial: Partial,
    tried: Tried,
}

impl Matcher {
    /// Whether the text so far is a whole match: generation may end here, and only here.
    ///
    /// Some reading has come to the end of `root`: a token that ends the generation is allowed only then.
    pub fn complete(&self) -> bool {
        self.stacks.iter().any(Vec::is_empty)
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
        self.stacks = next;
        self.tried = Tried::default();
    }

    fn state(&self, stacks: Vec<Stack>) -> State {
        let token_tops = stacks.iter().any(|s| s.last().is_some_and(|&top| self.grammar.element(top).is_token()));
        State { stacks, token_tops }
    }

    /// The state after `state` takes the code point `c`.
    fn step(&mut self, state: u32, c: u32) -> u32 {
        let key = u64::from(state) << 32 | u64::from(c);
        if let Some(&next) = self.tried.steps.get(&key) {
            return next;
        }
        let mut stacks = Vec::new();
        for stack in &self.tried.states[state as usize].stacks {
            self.grammar.accept_char(stack, c, &mut stacks);
        }
        stacks.sort_unstable();
        let next = match self.tried.numbers.get(&stacks) {
            _ if stacks.is_empty() => DEAD,
            Some(&number) => number,
            None => {
                let number = self.tried.states.len() as u32;
                self.tried.numbers.insert(stacks.clone(), number);
                self.tried.states.push(self.state(stacks));
                number
            }
        };
        self.tried.steps.insert(key, next);
        next
    }

    /// Whether the token `id` of `vocabulary` may come next.
    ///
    /// A token that ends the generation may come only when the text so far is complete. A token whose text is empty
    /// or begins with a zero byte may not come. Any other may when some reading takes each whole code point of its
    /// text in turn and then, if the text ends inside a UTF-8 sequence, is at a character set that some completion
    /// of the sequence could be in. A reading that comes to its end before the text does refuses the token. A token
    /// element takes a token by its id, whatever its text.
    ///
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp llama_grammar_reject_candidates narrows the candidates
    // stack by stack; this follows each token through the set of stacks, which keeps the same tokens: a token is kept
    // when some chain of stacks takes it, either way.
    pub fn allows(&mut self, vocabulary: &Vocabulary, id: u32) -> bool {
        if vocabulary.ends_generation(id) {
            return self.complete();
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
        if self.tried.states.is_empty() {
            let mut own = self.stacks.clone();
            own.sort_unstable();
            self.tried.numbers.insert(own.clone(), 0);
            let own = self.state(own);
            self.tried.states.push(own);
        }
        let mut state = 0u32;
        for &c in code_points {
            let at = &self.tried.states[state as usize];
            // More of the piece to come, and a token element next: the id decides, whatever the text.
            if at.token_tops && at.stacks.iter().any(|stack| self.token_top_takes(stack, id)) {
                return true;
            }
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
    pub fn mask(&mut self, vocabulary: &Vocabulary, logits: &mut [f32]) {
        for (id, logit) in logits.iter_mut().enumerate() {
            if !self.allows(vocabulary, id as u32) {
                *logit = f32::NEG_INFINITY;
            }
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
    /// not complete: a token that [`Matcher::allows`] refused. The matcher is then left with no readings (nothing
    /// is allowed); to try a token without that risk, try it on a clone ([`Matcher`] is `Clone`).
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
                current = advanced;
                if current.is_empty() {
                    break;
                }
            }
            for stack in current {
                if !next.contains(&stack) {
                    next.push(stack);
                }
            }
        }
        self.stacks = next;
        self.partial = tail;
        self.tried = Tried::default();
        if self.stacks.is_empty() { Err(unfit()) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grammar(text: &str) -> Arc<Grammar> {
        Arc::new(Grammar::parse(text, None).unwrap())
    }

    /// What does not load says why, and the limits are llama.cpp's.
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
        assert!(why("root ::= <think>").contains("no vocabulary"));
        assert!(why("root ::= \"a\" )").contains("expecting a newline"));
        assert!(why("root ::= *").contains("nothing to repeat"));
        // A maximum above 2000 is no maximum; a later definition replaces an earlier one.
        assert!(grammar("root ::= \"a\"{1,5000}").check(&"a".repeat(3000)).is_ok());
        assert!(grammar("root ::= x\nx ::= \"1\"\nx ::= \"2\"").check("2").is_ok());
        assert!(grammar("root ::= x\nx ::= \"1\"\nx ::= \"2\"").check("1").is_err());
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
}
