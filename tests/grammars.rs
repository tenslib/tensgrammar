//! The grammar language, what does not load, and matching: grammars written for these tests, each construct on its
//! own and in combination, with strings it must take and strings it must refuse.

use std::sync::Arc;

use tensgrammar::{Error, Grammar, TokenText, Vocabulary};

fn grammar(text: &str) -> Arc<Grammar> {
    match Grammar::parse(text, None) {
        Ok(grammar) => Arc::new(grammar),
        Err(e) => panic!("{text:?} does not load: {e}"),
    }
}

/// Asserts that `text`'s grammar takes every string of `yes` whole and none of `no`.
fn takes(text: &str, yes: &[&str], no: &[&str]) {
    let g = grammar(text);
    for s in yes {
        assert_eq!(g.check(s), Ok(()), "{text:?} should take {s:?}");
    }
    for s in no {
        assert!(g.check(s).is_err(), "{text:?} should refuse {s:?}");
    }
}

fn invalid(text: &str) -> String {
    match Grammar::parse(text, None) {
        Err(Error::Invalid(message)) => message,
        other => panic!("{text:?} should not load, got {other:?}"),
    }
}

#[test]
fn literals_and_their_escapes() {
    takes(r#"root ::= "plain""#, &["plain"], &["", "plai", "plains", "Plain"]);
    takes(r#"root ::= "tab\there\nnewline\rreturn""#, &["tab\there\nnewline\rreturn"], &["tab\\there"]);
    takes(r#"root ::= "q\"b\\s\[\]\-""#, &["q\"b\\s[]-"], &[]);
    takes(r#"root ::= "\x41\u00e9\U0001F642""#, &["A\u{e9}\u{1f642}"], &["Ae"]);
    // Characters outside ASCII written as themselves.
    takes(r#"root ::= "naïve café 中""#, &["na\u{ef}ve caf\u{e9} \u{4e2d}"], &[]);
    takes("root ::= \"\u{1f642}\u{e9}\"", &["\u{1f642}\u{e9}"], &["\u{1f642}"]);
    // An empty literal is nothing at all.
    takes(r#"root ::= "" "a" """#, &["a"], &["", "aa"]);
}

#[test]
fn character_classes() {
    takes("root ::= [abc]", &["a", "b", "c"], &["d", "", "ab"]);
    takes("root ::= [a-cx-z0]", &["a", "b", "c", "x", "z", "0"], &["d", "w", "1"]);
    takes("root ::= [^a-c]", &["d", "\u{e9}", "\n", " "], &["a", "b", "c", ""]);
    // A '-' just before ']' is itself; an escaped ']' and '-' are too.
    takes("root ::= [a-]", &["a", "-"], &["b"]);
    takes(r"root ::= [\]\-x]", &["]", "-", "x"], &["\\", "w"]);
    takes(r"root ::= [\x30-\x32\u00e0-\u00e2]", &["0", "1", "2", "\u{e0}", "\u{e2}"], &["3", "\u{e3}"]);
    takes("root ::= [\u{e0}-\u{ff}]", &["\u{e9}"], &["e"]);
    // Any character, including a newline and characters beyond the BMP.
    takes("root ::= . .", &["ab", "\n\u{1f642}"], &["a", "abc"]);
}

#[test]
fn rules_alternates_and_groups() {
    let g = r#"
        # a greeting, then who to
        root   ::= greet " " who ("!" | "?")
        greet  ::= "hi" | "hello" | "hey"   # three ways
        who    ::= name | "you"
        name   ::= [A-Z] [a-z]*
    "#;
    takes(g, &["hi you!", "hello Ann?", "hey Z!"], &["hi you", "hi ann!", "hallo you!", "hi  you!"]);
    // Groups may run over lines; a rule's top level may not, so a rule may follow on the next line.
    takes("root ::= (\n  \"a\" |\n  \"b\"\n) c\nc ::= \"c\"", &["ac", "bc"], &["a", "abc"]);
    // Nested groups and an empty alternate.
    takes(r#"root ::= ("x" ("y" | "") "z")"#, &["xyz", "xz"], &["xy", "yz"]);
    takes(r#"root ::= | "a""#, &["", "a"], &["b"]);
    // Windows line endings.
    takes("root ::= a b\r\na ::= \"1\"\r\nb ::= \"2\"\r\n", &["12"], &["1"]);
    // A name may hold digits and '-'.
    takes("root ::= x-1 x-2\nx-1 ::= \"a\"\nx-2 ::= \"b\"", &["ab"], &["ba"]);
}

#[test]
fn repetitions() {
    takes(r#"root ::= "a"*"#, &["", "a", "aaaaaaaa"], &["b", "ab"]);
    takes(r#"root ::= "a"+"#, &["a", "aaa"], &[""]);
    takes(r#"root ::= "a"? "b""#, &["b", "ab"], &["aab"]);
    takes(r#"root ::= "ab"{3}"#, &["ababab"], &["abab", "abababab", ""]);
    takes(r#"root ::= "a"{2,}"#, &["aa", "aaaaa"], &["a", ""]);
    takes(r#"root ::= "a"{2,4}"#, &["aa", "aaa", "aaaa"], &["a", "aaaaa"]);
    takes(r#"root ::= "a"{0,2} "b""#, &["b", "ab", "aab"], &["aaab"]);
    takes(r#"root ::= "a"{0} "b""#, &["b"], &["ab"]);
    takes(r#"root ::= "a"{ 1 , 2 }"#, &["a", "aa"], &["aaa"]);
    // A repeated group, a repeated class and a repetition of a repetition.
    takes(r#"root ::= ("x" [0-9]){1,2}"#, &["x1", "x1x9"], &["x", "x1x", "x1x2x3"]);
    takes(r#"root ::= [0-9]{3} "-" [0-9]{2}"#, &["123-45"], &["12-45", "123-456"]);
    takes(r#"root ::= ("a"{2}){2}"#, &["aaaa"], &["aa", "aaa", "aaaaaa"]);
    // A repetition applies to the last item only.
    takes(r#"root ::= "a" "b"*"#, &["a", "abbb"], &["abab", ""]);
    // A maximum above the limit is no maximum.
    takes(r#"root ::= "a"{1,2001}"#, &["a", &"a".repeat(2500)], &[""]);
}

#[test]
fn what_does_not_load() {
    assert!(invalid(r#"rot ::= "a""#).contains("no rule named root"));
    assert!(invalid("root ::= other").contains("other is used and not defined"));
    assert!(invalid(r#"root ::= root "a" | "b""#).contains("left-recursive"));
    // Left recursion through rules that may be empty, and through a chain of rules.
    assert!(invalid("root ::= e root \"a\" | \"a\"\ne ::= \"\"").contains("left-recursive"));
    assert!(invalid("root ::= x\nx ::= y \"1\"\ny ::= x \"2\" | \"3\"").contains("left-recursive"));
    // Recursion that is not leftmost is fine.
    takes(r#"root ::= "(" root ")" | """#, &["", "()", "((()))"], &["(()"]);
    assert!(invalid(r#"root ::= "a"#).contains("ends inside a literal"));
    assert!(invalid("root ::= [ab").contains("ends inside a literal or a class"));
    assert!(invalid(r#"root ::= "\z""#).contains("unknown escape"));
    assert!(invalid(r#"root ::= "\u12""#).contains("4 hex digits"));
    assert!(invalid("root ::= ( \"a\"").contains("expecting ')'"));
    assert!(invalid("root = \"a\"").contains("expecting ::="));
    assert!(invalid("root ::= \"a\" ]").contains("expecting a newline or the end"));
    assert!(invalid("root ::= +").contains("nothing to repeat"));
    assert!(invalid(r#"root ::= "a"{2"#).contains("expecting ','"));
    assert!(invalid(r#"root ::= "a"{2,3"#).contains("expecting '}'"));
    assert!(invalid(r#"root ::= "a"{x}"#).contains("expecting an integer"));
    assert!(invalid("::= \"a\"").contains("expecting a name"));
}

#[test]
fn the_limits() {
    // 2000 repetitions load, 2001 do not; nor does a repetition of a repetition past 2000 rules.
    assert!(Grammar::parse(r#"root ::= "a"{2000}"#, None).is_ok());
    assert!(invalid(r#"root ::= "a"{2001}"#).contains("2000"));
    assert!(invalid(r#"root ::= "a"{50}{50}"#).contains("2000"));
    // Groups nested 256 deep load; 257 do not.
    let nested = |depth: usize| format!("root ::= {}\"a\"{}", "(".repeat(depth), ")".repeat(depth));
    assert!(Grammar::parse(&nested(255), None).is_ok());
    assert!(invalid(&nested(257)).contains("nested more than 256"));
    // Rules chained more than 256 deep.
    let mut chain = String::from("root ::= r0\n");
    for i in 0..300 {
        chain.push_str(&format!("r{i} ::= r{}\n", i + 1));
    }
    chain.push_str("r300 ::= \"end\"\n");
    assert!(invalid(&chain).contains("chained more than 256"));
}

#[test]
fn check_says_where_a_string_stops_fitting() {
    let g = grammar(r#"root ::= "abc" [0-9]+"#);
    assert_eq!(g.check("abc12"), Ok(()));
    // The code point that no reading takes.
    assert_eq!(g.check("abx1"), Err(2));
    assert_eq!(g.check("abc1x"), Err(4));
    // The string's length when it ends before the grammar does; counted in code points.
    assert_eq!(g.check("abc"), Err(3));
    assert_eq!(g.check(""), Err(0));
    assert_eq!(grammar("root ::= \"\u{e9}\u{e9}x\"").check("\u{e9}\u{e9}y"), Err(2));
}

#[test]
fn text_and_code_points_through_a_matcher() {
    let g = grammar(r#"root ::= "<reply>" ("yes" | "no")"#);
    let mut m = g.matcher();
    m.accept_text("<reply>").unwrap();
    assert!(!m.complete());
    let mut taken = m.clone();
    for c in "no".chars() {
        taken.accept_code_point(c as u32);
    }
    assert!(taken.complete());
    // The clone moved on; the matcher it came from did not.
    assert!(!m.complete());
    m.accept_text("ye").unwrap();
    assert!(!m.complete());
    match g.matcher().accept_text("<answer>") {
        Err(Error::NotAllowed(message)) => assert!(message.contains("does not begin with")),
        other => panic!("{other:?}"),
    }
}

/// A tokenizer for the tests: a few special tokens by their text, anything else one token a character.
struct Tokens;

impl TokenText for Tokens {
    fn encode_special(&self, text: &str) -> Result<Vec<u32>, String> {
        match text {
            "<think>" => Ok(vec![7]),
            "</think>" => Ok(vec![8]),
            "<broken>" => Err("the tokenizer is broken".into()),
            _ => Ok(text.chars().map(|c| c as u32 + 100).collect()),
        }
    }
}

#[test]
fn tokens_written_by_id_and_by_text() {
    let pieces: Vec<Vec<u8>> =
        ["<eos>", "a", "b", "ab", "x", "y", "z", "<think>", "</think>"].iter().map(|p| p.as_bytes().to_vec()).collect();
    let v = Vocabulary::from_pieces(pieces, &[0]);
    let g = Arc::new(Grammar::parse(r#"root ::= <think> !</think>* </think> "a""#, Some(&Tokens)).unwrap());
    let mut m = g.matcher();
    let allowed = |m: &mut tensgrammar::Matcher| (0..9).filter(|&id| m.allows(&v, id)).collect::<Vec<u32>>();
    // A token element takes its token by id, whatever its text: "<think>" written as text would not do.
    assert_eq!(allowed(&mut m), [7]);
    m.accept(&v, 7).unwrap();
    // Any token but the closing one, which may come too; not the end of the generation.
    assert_eq!(allowed(&mut m), [1, 2, 3, 4, 5, 6, 7, 8]);
    m.accept(&v, 3).unwrap();
    m.accept(&v, 8).unwrap();
    // "ab" begins with "a" but goes on past the grammar's end.
    assert_eq!(allowed(&mut m), [1]);
    m.accept(&v, 1).unwrap();
    assert_eq!(allowed(&mut m), [0]);
    m.accept(&v, 0).unwrap();
    // By id, no tokenizer needed.
    assert!(Grammar::parse("root ::= <[7]> !<[8]>", None).is_ok());
    // Text that is not one token, a tokenizer's own error, and no tokenizer at all.
    let error = |text: &str| Grammar::parse(text, Some(&Tokens)).unwrap_err().to_string();
    assert!(error("root ::= <ab>").contains("is not one token"));
    assert!(error("root ::= <broken>").contains("the tokenizer is broken"));
    assert!(invalid("root ::= <think>").contains("no vocabulary"));
    assert!(invalid("root ::= <[7]").contains("expecting ']>'"));
}

#[test]
fn a_token_may_end_inside_a_character() {
    // "\u{20ac}" (the euro sign) is E2 82 AC; "\u{1f642}" is F0 9F 99 82.
    let pieces: Vec<&[u8]> =
        vec![b"</s>", b"\xE2", b"\xE2\x82", b"\xAC", b"\x82\xAC", b"\xF0\x9F", b"\x99\x82", b"\xFF", b"$", b"\xC3"];
    let v = Vocabulary::from_pieces(pieces.iter().map(|p| p.to_vec()).collect(), &[0]);
    let allowed = |m: &mut tensgrammar::Matcher| (0..10).filter(|&id| m.allows(&v, id)).collect::<Vec<u32>>();

    let g = grammar("root ::= [\u{20ac}$]+");
    let mut m = g.matcher();
    // The euro sign's first bytes may come, a 4-byte sequence's may not (all of its completions are outside the
    // set), nor a byte that is not UTF-8, nor a continuation byte with nothing to continue.
    assert_eq!(allowed(&mut m), [1, 2, 8]);
    m.accept(&v, 2).unwrap();
    assert!(!m.complete());
    // Only its last byte may follow; then the euro sign is whole.
    assert_eq!(allowed(&mut m), [3]);
    m.accept(&v, 3).unwrap();
    assert!(m.complete());
    // Split another way.
    m.accept(&v, 1).unwrap();
    m.accept(&v, 4).unwrap();
    assert!(m.complete());
    assert_eq!(allowed(&mut m), [0, 1, 2, 8]);

    // A negated set takes a beginning only when none of its completions is excluded: E2 and E2 82 could still
    // become many characters the set allows, but also the euro sign, so they are refused (as llama.cpp does).
    let g = grammar("root ::= [^\u{20ac}]");
    // FF is no UTF-8 at all; it is read as llama.cpp's decoder reads it, as the start of a four-byte sequence (past
    // the last code point), which the set does not exclude.
    let mut m = g.matcher();
    assert_eq!(allowed(&mut m), [5, 7, 8, 9]);
    m.accept(&v, 5).unwrap();
    // Continuation bytes may follow, one or two of them: F0 9F 82 AC is a playing card, and allowed.
    assert_eq!(allowed(&mut m), [3, 4, 6]);
    m.accept(&v, 6).unwrap();
    assert!(m.complete());
    // A token that no reading takes is an error.
    assert!(matches!(grammar("root ::= [\u{20ac}]").matcher().accept(&v, 8), Err(Error::NotAllowed(_))));
}

#[test]
fn the_end_of_generation_only_when_complete() {
    let v = Vocabulary::from_pieces(vec![b"<end>".to_vec(), b"a".to_vec(), Vec::new(), b"\0a".to_vec()], &[0]);
    let g = grammar(r#"root ::= "a"*"#);
    let mut m = g.matcher();
    // Complete at once (no "a" is a whole match), so the end may come; the empty piece and a zero byte never.
    assert!(m.allows(&v, 0) && m.allows(&v, 1) && !m.allows(&v, 2) && !m.allows(&v, 3));
    let g = grammar(r#"root ::= "a""#);
    let mut m = g.matcher();
    assert!(!m.allows(&v, 0));
    assert!(matches!(m.clone().accept(&v, 0), Err(Error::NotAllowed(_))));
    m.accept(&v, 1).unwrap();
    assert!(m.allows(&v, 0) && !m.allows(&v, 1));
    // An id outside the vocabulary is an empty piece.
    assert!(!m.allows(&v, 99));
}

/// A small generator of pseudo-random numbers, so the test is the same on every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self, below: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % below
    }
}

#[test]
fn the_mask_and_allows_agree_and_follow_the_text() {
    let g = grammar(
        r#"
        root ::= "{" ws pair (ws "," ws pair)* ws "}"
        pair ::= "\"" [a-zé]+ "\"" ws ":" ws [0-9]+
        ws   ::= [ \n]*
    "#,
    );
    // Pieces from the grammar's own alphabet, some cut inside a character.
    let alphabet: Vec<&[u8]> =
        vec![b"{", b"}", b"\"", b":", b",", b" ", b"\n", b"a", b"z", b"7", b"0", b"\xC3", b"\xA9", b"!"];
    let mut numbers = Numbers(0x5EED);
    let mut pieces = vec![b"<end>".to_vec()];
    for _ in 0..400 {
        let len = 1 + numbers.next(4) as usize;
        pieces.push((0..len).flat_map(|_| alphabet[numbers.next(alphabet.len() as u64) as usize].to_vec()).collect());
    }
    let v = Vocabulary::from_pieces(pieces.clone(), &[0]);
    // Walk: at each step mask, compare with allows, take a random allowed token, and check that the text so far
    // is a beginning of the grammar.
    for walk in 0..20 {
        let mut m = g.matcher();
        let mut text = Vec::new();
        for _ in 0..40 {
            let mut logits = vec![0.0f32; pieces.len()];
            m.mask(&v, &mut logits);
            let kept: Vec<u32> = (0..pieces.len() as u32).filter(|&id| logits[id as usize] == 0.0).collect();
            let allowed: Vec<u32> = (0..pieces.len() as u32).filter(|&id| m.allows(&v, id)).collect();
            assert_eq!(kept, allowed, "walk {walk}");
            if allowed.is_empty() {
                break;
            }
            let id = allowed[numbers.next(allowed.len() as u64) as usize];
            m.accept(&v, id).unwrap();
            if id == 0 {
                let text = String::from_utf8(text.clone()).unwrap();
                assert_eq!(g.check(&text), Ok(()), "walk {walk}: {text:?}");
                break;
            }
            text.extend_from_slice(&pieces[id as usize]);
            // A token that the matcher took is a beginning of something the grammar takes: whole code points so far
            // are not refused by check before their end.
            let whole = String::from_utf8_lossy(&text);
            let whole = whole.trim_end_matches('\u{fffd}');
            if let Err(at) = g.check(whole) {
                assert_eq!(at, whole.chars().count(), "walk {walk}: {whole:?}");
            }
        }
    }
}

/// The mask against another way to the same answer: a token whose text is whole code points is allowed exactly when
/// a copy of the matcher takes it (`accept` follows the text through the grammar itself, with no table of states or
/// classes of code points). Character sets with ranges, negations and single characters, and tokens made of the
/// characters at their edges, so that a class of code points that began or ended one too early would show.
#[test]
fn the_mask_is_what_accepting_each_token_would_say() {
    let g = grammar(
        r#"
        root   ::= item ("," item)* "."
        item   ::= hex | word | quoted | wide
        hex    ::= "0x" [0-9a-fA-F]{1,4}
        word   ::= [g-z] [a-z_]*
        quoted ::= "\"" ([^"\\\x00-\x1F] | "\\" ["\\nt])* "\""
        wide   ::= [\u00e0-\u00ff\u4e00-\u4e2d] . [^\u00e9]
    "#,
    );
    // The characters at and beside every edge of those sets.
    let alphabet = [
        "0",
        "9",
        "/",
        ":",
        "a",
        "f",
        "g",
        "z",
        "`",
        "{",
        "A",
        "F",
        "G",
        "@",
        "x",
        "_",
        "\"",
        "\\",
        "n",
        "t",
        ",",
        ".",
        " ",
        "\u{1f}",
        "\u{20}",
        "\u{df}",
        "\u{e0}",
        "\u{e9}",
        "\u{ff}",
        "\u{100}",
        "\u{4dff}",
        "\u{4e00}",
        "\u{4e2d}",
        "\u{4e2e}",
        "\u{1f642}",
        "\n",
    ];
    let mut numbers = Numbers(0xC1A55);
    let mut pieces = vec![b"<end>".to_vec()];
    for symbol in alphabet {
        pieces.push(symbol.as_bytes().to_vec());
    }
    for _ in 0..600 {
        let len = 2 + numbers.next(3) as usize;
        let text: String = (0..len).map(|_| alphabet[numbers.next(alphabet.len() as u64) as usize]).collect();
        pieces.push(text.into_bytes());
    }
    let v = Vocabulary::from_pieces(pieces.clone(), &[0]);
    let mut compared = 0;
    for walk in 0..12 {
        let mut m = g.matcher();
        for _ in 0..30 {
            let mut logits = vec![0.0f32; pieces.len()];
            m.mask(&v, &mut logits);
            let mut allowed = Vec::new();
            for id in 0..pieces.len() as u32 {
                let masked = logits[id as usize] == 0.0;
                let taken = m.clone().accept(&v, id).is_ok();
                assert_eq!(
                    masked,
                    taken,
                    "walk {walk}: token {id} {:?}",
                    String::from_utf8_lossy(&pieces[id as usize])
                );
                if masked {
                    allowed.push(id);
                }
                compared += 1;
            }
            if allowed.is_empty() {
                break;
            }
            let id = allowed[numbers.next(allowed.len() as u64) as usize];
            m.accept(&v, id).unwrap();
            if id == 0 {
                break;
            }
            // The same again from a copy, which starts with nothing kept: what a matcher keeps from earlier tokens
            // changes no answer.
            let mut fresh = m.clone();
            let mut again = vec![0.0f32; pieces.len()];
            fresh.mask(&v, &mut again);
            let mut kept = vec![0.0f32; pieces.len()];
            m.mask(&v, &mut kept);
            assert_eq!(kept, again, "walk {walk}");
        }
    }
    assert!(compared > 30_000, "{compared} tokens compared");
}
