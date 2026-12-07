//! Grammars and JSON schemas from an untrusted caller: each is refused with an error, or handled in time and
//! memory near its size, never by ending the process.

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;
use tensgrammar::{Error, Grammar};

fn quick(started: Instant) {
    assert!(started.elapsed() < Duration::from_secs(10), "took {:?}", started.elapsed());
}

/// Rules that each name the next twice: the check for left recursion looks at each rule once.
#[test]
fn rules_that_name_the_next_twice_load_quickly() {
    let mut text = String::from("root ::= r0\n");
    for i in 0..40 {
        text.push_str(&format!("r{i} ::= r{0} | r{0}\n", i + 1));
    }
    text.push_str("r40 ::= \"x\"\n");
    let started = Instant::now();
    let grammar = Arc::new(Grammar::parse(&text, None).unwrap());
    assert!(grammar.check("x").is_ok());
    quick(started);
}

/// A grammar with thousands of readings at its start: duplicates are taken out in time near their number.
#[test]
fn many_readings_are_kept_apart_quickly() {
    let mut text = String::from("root ::= r0\n");
    for i in 0..13 {
        text.push_str(&format!("r{i} ::= r{0} \"a\" | r{0} \"b\"\n", i + 1));
    }
    text.push_str("r13 ::= \"x\"\n");
    let grammar = Arc::new(Grammar::parse(&text, None).unwrap());
    let started = Instant::now();
    let mut matcher = grammar.matcher();
    matcher.accept_text("x").unwrap();
    quick(started);
}

/// An object with ten thousand optional properties is refused, not converted until the stack runs out.
#[test]
fn too_many_optional_properties_are_refused() {
    let properties: serde_json::Map<String, serde_json::Value> =
        (0..10_000).map(|i| (format!("p{i}"), json!({"type": "integer"}))).collect();
    let schema = json!({"type": "object", "properties": properties});
    let started = Instant::now();
    assert!(matches!(Grammar::from_json_schema(&schema), Err(Error::Schema(_))));
    quick(started);
    // Two hundred still convert, as they did.
    let properties: serde_json::Map<String, serde_json::Value> =
        (0..200).map(|i| (format!("p{i}"), json!({"type": "integer"}))).collect();
    assert!(Grammar::from_json_schema(&json!({"type": "object", "properties": properties})).is_ok());
}

/// A schema whose grammar asks for more than a grammar may hold is a schema error, as documented.
#[test]
fn a_schema_whose_grammar_cannot_load_is_a_schema_error() {
    for schema in [json!({"type": "array", "minItems": 100_000}), json!({"type": "string", "minLength": 3000})] {
        assert!(matches!(Grammar::from_json_schema(&schema), Err(Error::Schema(_))), "{schema}");
    }
}

/// A pattern with a negative count is refused with its reason (it once became a grammar that did not load), and a
/// pattern holding a zero byte makes a grammar that loads (the byte is written with an escape).
#[test]
fn negative_counts_and_zero_bytes_in_patterns() {
    // An unsupported pattern leaves the string free, with a warning that says why.
    let (_, warnings) = Grammar::from_json_schema(&json!({"type": "string", "pattern": "^a{-1}$"})).unwrap();
    assert!(warnings.iter().any(|w| w.contains("negative count")), "{warnings:?}");
    for pattern in [format!("^a{}b$", char::from(0)), format!("^[a{}]+$", char::from(0))] {
        let made = Grammar::from_json_schema(&json!({"type": "string", "pattern": pattern}));
        assert!(made.is_ok(), "{:?}", made.err());
    }
}
