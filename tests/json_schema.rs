//! JSON schemas turned into grammars: schemas written for these tests, with JSON texts the grammar must take and
//! texts it must refuse.

use std::sync::Arc;

use serde_json::{Value, json};
use tensgrammar::{Error, Grammar, json_schema};

fn grammar(schema: &Value) -> Arc<Grammar> {
    let (grammar, warnings) = Grammar::from_json_schema(schema).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    Arc::new(grammar)
}

/// Asserts that `schema`'s grammar takes every text of `yes` and none of `no`.
fn takes(schema: Value, yes: &[&str], no: &[&str]) {
    let g = grammar(&schema);
    for text in yes {
        assert_eq!(g.check(text), Ok(()), "{schema} should take {text:?}");
    }
    for text in no {
        assert!(g.check(text).is_err(), "{schema} should refuse {text:?}");
    }
}

/// The grammar's JSON is llama.cpp's: a string's escapes are JSON's but for `\/`, white space may not stand after
/// a whole value (`[1 ,2]`), and a time needs its zone.
#[test]
fn the_simple_types() {
    takes(json!({"type": "boolean"}), &["true", "false"], &["True", "1", "\"true\""]);
    takes(json!({"type": "null"}), &["null"], &["", "nil"]);
    takes(json!({"type": "integer"}), &["0", "7", "-12", "1234567890"], &["01", "1.5", "+1", "-", "1e3"]);
    takes(
        json!({"type": "number"}),
        &["0", "-0.25", "3.0", "6.02e23", "1E-7", "-1e+2"],
        &["01", ".5", "1.", "1e", "--1", "NaN", "Infinity"],
    );
    takes(
        json!({"type": "string"}),
        &[r#""""#, r#""plain""#, r#""tab\tquote\"slash\\\u00e9\b\f""#, "\"caf\u{e9} \u{1f642}\""],
        &[r#""unclosed"#, r#""bad \q escape""#, "\"raw\ncontrol\"", r#""\u12""#, "plain", r#""\/""#],
    );
}

#[test]
fn objects() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["name"],
        "additionalProperties": false
    });
    takes(
        schema,
        &[
            r#"{"name":"Ann"}"#,
            r#"{ "name" : "Ann", "age" : 30 }"#,
            r#"{"name":"Ann","age":30,"tags":["a","b"]}"#,
            r#"{"name":"Ann","tags":[]}"#,
            "{\n  \"name\": \"Ann\"\n}",
        ],
        &[
            "{}",
            r#"{"age":30}"#,
            // The required come first, then the optional ones in the schema's order.
            r#"{"age":30,"name":"Ann"}"#,
            r#"{"name":"Ann","tags":[],"age":30}"#,
            r#"{"name":"Ann","other":1}"#,
            r#"{"name":"Ann","name":"Bo"}"#,
            r#"{"name":"Ann",}"#,
        ],
    );
    // Other properties: any value when the schema says true, those of a schema when it gives one.
    takes(
        json!({"type": "object", "properties": {"id": {"type": "integer"}}, "additionalProperties": true}),
        &[r#"{"id":1}"#, r#"{"id":1,"x":[null,{"y":"z"}]}"#, r#"{"x":true}"#],
        &[r#"{"id":"one"}"#],
    );
    takes(
        json!({"type": "object", "additionalProperties": {"type": "number"}}),
        &["{}", r#"{"a":1,"b":2.5}"#],
        &[r#"{"a":"1"}"#],
    );
    // An object with no properties named allows any object.
    takes(json!({"type": "object"}), &["{}", r#"{"k":[1,{"x":null}]}"#], &["[]", "null"]);
}

#[test]
fn arrays_and_tuples() {
    takes(
        json!({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}),
        &["[1]", "[1,2,3]", "[ 1, 2 ]"],
        &["[]", "[1,2,3,4]", "[1,]", r#"["1"]"#],
    );
    takes(json!({"type": "array", "items": {"type": "boolean"}}), &["[]", "[true,false,true]"], &["[1]"]);
    takes(
        json!({"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}]}),
        &[r#"["a",1]"#],
        &[r#"["a"]"#, r#"[1,"a"]"#, r#"["a",1,2]"#],
    );
}

/// A schema whose minimum is above its maximum asks for exactly the minimum: items, characters, and a pattern's
/// `{m,n}`.
#[test]
fn a_maximum_below_the_minimum_is_the_minimum() {
    takes(
        json!({"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 1}),
        &["[1,2,3]"],
        &["[1]", "[1,2]", "[1,2,3,4]"],
    );
    takes(json!({"type": "string", "minLength": 3, "maxLength": 1}), &[r#""abc""#], &[r#""a""#, r#""abcd""#]);
    takes(json!({"type": "string", "pattern": "^a{3,1}$"}), &[r#""aaa""#], &[r#""a""#, r#""aaaa""#]);
}

#[test]
fn choices_and_values() {
    takes(json!({"enum": ["red", "green", 3, null]}), &[r#""red""#, r#""green""#, "3", "null"], &[r#""blue""#, "4"]);
    takes(json!({"const": {"k": [1, "two"]}}), &[r#"{"k":[1,"two"]}"#], &[r#"{"k":[1]}"#]);
    for keyword in ["anyOf", "oneOf"] {
        takes(json!({keyword: [{"type": "integer"}, {"type": "string"}]}), &["5", r#""five""#], &["true", "5.5"]);
    }
    takes(json!({"type": ["integer", "null"]}), &["1", "null"], &[r#""1""#]);
    // allOf merges objects into one.
    takes(
        json!({"allOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"]}
        ]}),
        &[r#"{"a":1,"b":"x"}"#],
        &[r#"{"a":1}"#, r#"{"b":"x"}"#],
    );
}

#[test]
fn references() {
    let schema = json!({
        "$defs": {"point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
        "definitions": {"label": {"type": "string", "maxLength": 3}},
        "type": "object",
        "properties": {"at": {"$ref": "#/$defs/point"}, "label": {"$ref": "#/definitions/label"}},
        "required": ["at", "label"]
    });
    takes(
        schema,
        &[r#"{"at":[1,2.5],"label":"abc"}"#],
        &[r#"{"at":[1],"label":"a"}"#, r#"{"at":[1,2],"label":"abcd"}"#],
    );
    // A schema that refers to itself: a tree.
    takes(
        json!({"$defs": {"node": {"type": "object", "properties": {"kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "additionalProperties": false}},
               "$ref": "#/$defs/node"}),
        &["{}", r#"{"kids":[{},{"kids":[{}]}]}"#],
        &[r#"{"kids":[1]}"#],
    );
    // Only references within the document.
    let error = |schema: Value| match Grammar::from_json_schema(&schema) {
        Err(Error::Schema(message)) => message,
        other => panic!("{schema} should not convert, got {other:?}"),
    };
    assert!(!error(json!({"$ref": "https://example.com/schema.json"})).is_empty());
    assert!(!error(json!({"$ref": "#/$defs/missing"})).is_empty());
}

#[test]
fn integer_bounds() {
    takes(
        json!({"type": "integer", "minimum": 5, "maximum": 120}),
        &["5", "9", "10", "99", "100", "120"],
        &["4", "0", "-5", "121", "200", "1000", "05"],
    );
    takes(json!({"type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 10}), &["1", "9"], &["0", "10", "-1"]);
    takes(json!({"type": "integer", "minimum": -3}), &["-3", "-1", "0", "42", "100000"], &["-4", "-10"]);
    takes(json!({"type": "integer", "maximum": -2}), &["-2", "-15", "-1000"], &["-1", "0", "3"]);
    takes(json!({"type": "integer", "minimum": -20, "maximum": -10}), &["-20", "-15", "-10"], &["-9", "-21", "10"]);
}

#[test]
fn strings_by_length_pattern_and_format() {
    takes(
        json!({"type": "string", "minLength": 2, "maxLength": 4}),
        &[r#""ab""#, r#""abcd""#, "\"\u{e9}\u{e9}\""],
        &[r#""a""#, r#""abcde""#],
    );
    takes(
        json!({"type": "string", "pattern": "^[a-c]{2}[0-9]$"}),
        &[r#""ab7""#],
        &[r#""ab""#, r#""ad7""#, r#""ab77""#],
    );
    takes(json!({"type": "string", "pattern": "^(yes|no)!?$"}), &[r#""yes""#, r#""no!""#], &[r#""maybe""#]);
    takes(json!({"type": "string", "format": "date"}), &[r#""2026-12-05""#], &[r#""2026-13-05""#, r#""26-12-05""#]);
    takes(
        json!({"type": "string", "format": "time"}),
        &[r#""23:59:59Z""#, r#""08:30:00.250Z""#, r#""08:30:00+01:00""#],
        &[r#""23:59:59""#, r#""24:00:00Z""#, r#""8:30Z""#],
    );
    takes(json!({"type": "string", "format": "date-time"}), &[r#""2026-12-05T10:20:30Z""#], &[r#""2026-12-05""#]);
    takes(
        json!({"type": "string", "format": "uuid"}),
        &[r#""123e4567-e89b-12d3-a456-426614174000""#],
        &[r#""123e4567e89b12d3a456426614174000""#, r#""xyz""#],
    );
    // An unknown format is passed over: any string.
    takes(json!({"type": "string", "format": "colour"}), &[r#""anything""#], &["1"]);
}

#[test]
fn what_the_grammar_cannot_hold_is_a_warning_or_an_error() {
    // A pattern that is not anchored: a warning, and the string takes any text.
    let (unanchored, warnings) = Grammar::from_json_schema(&json!({"type": "string", "pattern": "[0-9]+"})).unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert_eq!(Arc::new(unanchored).check(r#""not digits""#), Ok(()));
    // A pattern that is not a regular expression: an error.
    assert!(matches!(Grammar::from_json_schema(&json!({"type": "string", "pattern": "^(ab$"})), Err(Error::Schema(_))));
    // A schema nested deeper than the limit.
    let mut deep = json!({"type": "integer"});
    for _ in 0..200 {
        deep = json!({"type": "array", "items": deep});
    }
    assert!(matches!(Grammar::from_json_schema(&deep), Err(Error::Schema(_))));
    // Not a schema at all.
    assert!(Grammar::from_json_schema(&json!("a string")).is_err());
}

#[test]
fn space_between_tokens() {
    let g = grammar(&json!({"type": "array", "items": {"type": "integer"}}));
    // Nothing, a space, or one or two newlines and then up to 20 spaces or tabs.
    assert_eq!(g.check("[1, 2]"), Ok(()));
    assert_eq!(g.check("[\n\t1,\n\n  2\n]"), Ok(()));
    assert_eq!(g.check(&format!("[\n{}1]", " ".repeat(20))), Ok(()));
    assert!(g.check(&format!("[\n{}1]", " ".repeat(21))).is_err());
    assert!(g.check("[1,  2]").is_err(), "two spaces");
    assert!(g.check("[\n\n\n1]").is_err(), "three newlines");
}

#[test]
fn a_schema_without_a_type_is_read_by_its_keywords() {
    takes(json!({"properties": {"x": {"type": "integer"}}}), &["{}", r#"{"x":1}"#], &["1"]);
    takes(json!({"items": {"type": "integer"}}), &["[]", "[1,2]"], &["{}"]);
    takes(json!({"maxLength": 2}), &[r#""ab""#], &[r#""abc""#]);
    // No keyword at all: any JSON value.
    takes(json!({}), &["1", r#""s""#, "[null]", r#"{"a":{}}"#, "true"], &["", "nul"]);
}

#[test]
fn the_grammar_text_is_the_same_each_time() {
    let schema = json!({"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}});
    let first = json_schema::convert(&schema).unwrap();
    assert_eq!(first, json_schema::convert(&schema).unwrap());
    assert!(first.gbnf.contains("root ::= "), "{}", first.gbnf);
    // It loads, and a property keeps the place the schema gave it.
    let g = Arc::new(Grammar::parse(&first.gbnf, None).unwrap());
    assert_eq!(g.check(r#"{"b":"x","a":1}"#), Ok(()));
    assert!(g.check(r#"{"a":1,"b":"x"}"#).is_err());
}

/// A boolean schema stands wherever a schema may: `true` takes any value, as `{}` does; `false` takes nothing, which a
/// grammar cannot say, so it is refused.
#[test]
fn boolean_schemas() {
    takes(json!(true), &["1", r#""x""#, "[]", r#"{"k":null}"#], &[]);
    takes(
        json!({"type": "object", "properties": {"a": true}, "required": ["a"]}),
        &[r#"{"a":[1]}"#, r#"{"a":"x"}"#],
        &["{}"],
    );
    takes(json!({"type": "array", "items": true}), &["[]", r#"[1,"x",null]"#], &["{}"]);
    takes(json!({"anyOf": [true, {"type": "integer"}]}), &["5", r#""five""#], &[]);
    for schema in
        [json!(false), json!({"type": "object", "properties": {"a": false}}), json!({"type": "array", "items": false})]
    {
        match Grammar::from_json_schema(&schema) {
            Err(Error::Schema(message)) => assert!(message.contains("false schema"), "{schema}: {message}"),
            other => panic!("{schema} should be refused: {other:?}"),
        }
    }
}

/// oneOf or anyOf beside properties: the alternatives are left out, and the schema is its object of those properties.
#[test]
fn alternatives_beside_properties_are_left_out() {
    for keyword in ["oneOf", "anyOf"] {
        takes(
            json!({"type": "object", "properties": {"a": {"type": "integer"}},
                   keyword: [{"required": ["a"]}, {"properties": {"b": {"type": "string"}}}]}),
            &["{}", r#"{"a":1}"#],
            &[r#""s""#, r#"{"b":"x"}"#],
        );
    }
}
