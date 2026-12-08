//! # JSON schema to GBNF
//!
//! A JSON schema says what a JSON value may be; this turns one into a grammar ([`super::Grammar`]) whose strings
//! are the JSON texts the schema allows, so that a model can be held to it.
//!
//! ```text
//!   {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
//!        | convert: the schema is read (its "$ref"s resolved in the document), then a rule is made for each part,
//!        | with built-in rules for JSON's own values
//!        v
//!   name-kv ::= "\"name\"" space ":" space string
//!   root ::= "{" space name-kv space "}"
//!   ...
//! ```
//!
//! ## The keywords
//!
//! - `type` (a name, or a list of names, read as `anyOf`); `enum` and `const`;
//! - `anyOf` and `oneOf` (both read as alternatives); `allOf` (objects merged into one);
//! - `$ref`, to `#/...` within the same document (any other reference is an error);
//! - for objects: `properties`, `required`, `additionalProperties`;
//! - for arrays: `items`, `prefixItems`, `minItems`, `maxItems`;
//! - for strings: `minLength`, `maxLength`, `pattern` (anchored with `^` and `$`), `format` (`date`, `time`,
//!   `date-time`, `uuid`; `uuid1` to `uuid5` as `uuid`);
//! - for integers: `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`.
//!
//! A schema without `type` is read by its keywords: `properties` make an object, then `allOf`, `items` an array, a
//! string's keywords a string; with none of them it allows any value. Every other keyword is ignored without a
//! warning: `multipleOf`, `uniqueItems`, bounds on numbers that are not integers, formats not listed above. A
//! `pattern` that is not anchored, or uses what the converter does not support, is a warning
//! ([`SchemaGrammar::warnings`]) and the string then takes any text.
//!
//! The JSON is written this way: white space may follow `{`, `[`, `:` and `,` and precede `}` and `]` (nothing, one
//! space, or one or two newlines and up to 20 spaces or tabs), but not follow a whole value; strings have JSON's
//! escapes but `\/`; a `time` needs its zone. Objects list their required
//! properties first, then the optional ones, each in the order the schema writes them (serde_json's
//! `preserve_order`, which this crate turns on).
//!
//! ## JSON inside other text
//!
//! [`Builder`] puts schemas' rules into a larger grammar beside rules written by hand, for output where JSON stands
//! inside other text, such as a model's tool call (`<call>` then the arguments as JSON). [`Tree`], [`Part`],
//! [`properties`] and [`may_be_string`] read a schema part by part, for formats that write a value's parts in a
//! form of their own (an argument as plain text, an object as nested elements) and still follow the schema.

// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema.cpp and common/json-schema-to-grammar.cpp: this follows them
// function for function (NOTICE.md credits them). Keeping the schema's key order is what llama.cpp's JSON type does.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::Value;

use crate::{Error, Result};

/// How deep a schema, a chain of `$ref`s or a pattern's groups may nest.
// UPSTREAM llama.cpp f6d944f6d5d3 common/common.h 34, `COMMON_RECURSIVE_LIMIT`.
const RECURSIVE_LIMIT: usize = 128;

/// A string's `format`, of those that become grammars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    None,
    Date,
    Time,
    DateTime,
    Uuid,
}

/// A schema as read: what kind of value it allows.
// As llama.cpp's `common_chat_schema` nodes.
#[derive(Debug, Clone)]
enum Node {
    /// Any JSON value.
    Any,
    /// `$ref`: the schema of that name in [`Reader::refs`].
    Ref(String),
    AnyOf(Vec<Node>),
    AllOf(Vec<Node>),
    Const(Value),
    Enum(Vec<Value>),
    Null,
    Boolean,
    Number,
    /// `i64::MIN` and `i64::MAX` for no bound.
    Integer {
        minimum: i64,
        maximum: i64,
    },
    /// `max_length` -1 for no bound.
    String {
        pattern: String,
        format: Format,
        min_length: i32,
        max_length: i32,
    },
    /// `max_items` -1 for no bound.
    Array {
        items: Box<Node>,
        min_items: i32,
        max_items: i32,
    },
    /// An array of exactly these items.
    Tuple(Vec<Node>),
    /// Properties as (name, schema, required), and the schema of any others (`None`: there may be none).
    Object {
        properties: Vec<(String, Node, bool)>,
        additional: Option<Box<Node>>,
    },
}

/// An error's text.
// Worded as llama.cpp words it.
type Fallible<T> = std::result::Result<T, String>;

fn fail<T>(path: &str, message: impl AsRef<str>) -> Fallible<T> {
    Err(format!("JSON schema error at {path}: {}", message.as_ref()))
}

fn too_deep<T>() -> Fallible<T> {
    Err(format!("JSON schema is nested more than {RECURSIVE_LIMIT} levels deep"))
}

/// Reads a schema document into nodes, the keywords of the module's documentation.
// As llama.cpp's `common_chat_schema_builder`.
struct Reader<'a> {
    root: &'a Value,
    /// The targets of the `$ref`s met, by the reference's text.
    refs: BTreeMap<String, Node>,
    /// The `$ref`s whose targets are being read: one that leads back to itself stops there.
    reading: BTreeSet<String>,
    depth: usize,
}

impl<'a> Reader<'a> {
    /// A count such as `minItems`: `default` when absent.
    fn count(schema: &Value, key: &str, path: &str, default: i32) -> Fallible<i32> {
        let Some(value) = schema.get(key) else { return Ok(default) };
        match value.as_u64() {
            Some(n) => Ok(i32::try_from(n).unwrap_or(i32::MAX - 1)),
            None => fail(path, format!("{key} must be a non-negative integer")),
        }
    }

    /// An integer's bound. "a fractional bound is rounded inwards, towards the integers it still admits"
    fn bound(value: &Value, key: &str, path: &str, round_up: bool) -> Fallible<i64> {
        if let Some(n) = value.as_i64() {
            return Ok(n);
        }
        match value.as_f64() {
            Some(d) => Ok(if round_up { d.ceil() } else { d.floor() } as i64),
            None => fail(path, format!("{key} must be a number")),
        }
    }

    fn format(schema: &Value, path: &str) -> Fallible<Format> {
        let Some(value) = schema.get("format") else { return Ok(Format::None) };
        let Some(format) = value.as_str() else { return fail(path, "format must be a string") };
        Ok(match format {
            "date" => Format::Date,
            "time" => Format::Time,
            "date-time" => Format::DateTime,
            "uuid" | "uuid1" | "uuid2" | "uuid3" | "uuid4" | "uuid5" => Format::Uuid,
            _ => Format::None,
        })
    }

    /// The schema a `$ref` of the form `#/a/b` names: members of objects and places in arrays, from the root.
    fn resolve(&self, reference: &str, path: &str) -> Fallible<&'a Value> {
        let mut target = self.root;
        for selector in reference[1..].split('/').skip(1) {
            target = match target {
                Value::Object(members) if members.contains_key(selector) => &members[selector],
                Value::Array(items) => match selector.parse::<usize>().ok().and_then(|i| items.get(i)) {
                    Some(item) => item,
                    None => return fail(path, format!("cannot resolve $ref {reference}, {selector} is out of range")),
                },
                _ => return fail(path, format!("cannot resolve $ref {reference}, {selector} not found")),
            };
        }
        Ok(target)
    }

    fn reference(&mut self, value: &Value, path: &str) -> Fallible<Node> {
        let Some(reference) = value.as_str() else { return fail(path, "$ref must be a string") };
        if !reference.starts_with("#/") {
            return fail(
                path,
                format!("unsupported $ref {reference}, only references into the same document are supported"),
            );
        }
        if !self.refs.contains_key(reference) && !self.reading.contains(reference) {
            self.reading.insert(reference.to_string());
            let target = self.resolve(reference, path)?;
            let node = self.node(target, reference)?;
            self.reading.remove(reference);
            self.refs.insert(reference.to_string(), node);
        }
        Ok(Node::Ref(reference.to_string()))
    }

    fn alternatives(&mut self, alternatives: &Value, path: &str) -> Fallible<Vec<Node>> {
        let Some(alternatives) = alternatives.as_array() else { return fail(path, "must be an array of schemas") };
        if alternatives.is_empty() {
            return fail(path, "must not be empty");
        }
        alternatives.iter().enumerate().map(|(i, alternative)| self.node(alternative, &format!("{path}/{i}"))).collect()
    }

    fn object(&mut self, schema: &Value, path: &str) -> Fallible<Node> {
        let required: HashSet<&str> = match schema.get("required") {
            Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).collect(),
            _ => HashSet::new(),
        };
        let mut properties = Vec::new();
        if let Some(listed) = schema.get("properties") {
            let Some(listed) = listed.as_object() else { return fail(path, "properties must be an object") };
            for (name, property) in listed {
                let node = self.node(property, &format!("{path}/properties/{name}"))?;
                properties.push((name.clone(), node, required.contains(name.as_str())));
            }
        }
        // Other properties: none when `additionalProperties` is absent and `properties` given; any value when it is
        // absent without `properties`, or true; those of its schema when it is one.
        let additional = match schema.get("additionalProperties") {
            Some(Value::Bool(true)) => Some(Box::new(Node::Any)),
            Some(Value::Bool(false)) => None,
            Some(additional @ Value::Object(_)) => {
                Some(Box::new(self.node(additional, &format!("{path}/additionalProperties"))?))
            }
            Some(_) => return fail(path, "additionalProperties must be a boolean or a schema"),
            None if schema.get("properties").is_none() => Some(Box::new(Node::Any)),
            None => None,
        };
        Ok(Node::Object { properties, additional })
    }

    fn array(&mut self, schema: &Value, path: &str) -> Fallible<Node> {
        // "items" wins when both are present; a list of schemas is a tuple.
        let key = if schema.get("items").is_some() { "items" } else { "prefixItems" };
        let items = match schema.get(key) {
            Some(Value::Array(items)) => {
                let items = items.iter().enumerate().map(|(i, item)| self.node(item, &format!("{path}/{key}/{i}")));
                return Ok(Node::Tuple(items.collect::<Fallible<_>>()?));
            }
            Some(items) => self.node(items, &format!("{path}/{key}"))?,
            None => Node::Any,
        };
        Ok(Node::Array {
            items: Box::new(items),
            min_items: Self::count(schema, "minItems", path, 0)?,
            max_items: Self::count(schema, "maxItems", path, -1)?,
        })
    }

    fn string(schema: &Value, path: &str) -> Fallible<Node> {
        let pattern = match schema.get("pattern") {
            Some(Value::String(pattern)) => pattern.clone(),
            Some(_) => return fail(path, "pattern must be a string"),
            None => String::new(),
        };
        Ok(Node::String {
            pattern,
            format: Self::format(schema, path)?,
            min_length: Self::count(schema, "minLength", path, 0)?,
            max_length: Self::count(schema, "maxLength", path, -1)?,
        })
    }

    fn integer(schema: &Value, path: &str) -> Fallible<Node> {
        let (mut minimum, mut maximum) = (i64::MIN, i64::MAX);
        if let Some(value) = schema.get("minimum") {
            minimum = Self::bound(value, "minimum", path, true)?;
        } else if let Some(value) = schema.get("exclusiveMinimum") {
            minimum = Self::bound(value, "exclusiveMinimum", path, false)?.saturating_add(1);
        }
        if let Some(value) = schema.get("maximum") {
            maximum = Self::bound(value, "maximum", path, false)?;
        } else if let Some(value) = schema.get("exclusiveMaximum") {
            maximum = Self::bound(value, "exclusiveMaximum", path, true)?.saturating_sub(1);
        }
        Ok(Node::Integer { minimum, maximum })
    }

    fn node(&mut self, schema: &Value, path: &str) -> Fallible<Node> {
        self.depth += 1;
        let node = if self.depth > RECURSIVE_LIMIT { too_deep() } else { self.node_at(schema, path) };
        self.depth -= 1;
        node
    }

    // UPSTREAM llama.cpp a9d9b7e28652 common/json-schema.cpp build_node_impl
    fn node_at(&mut self, schema: &Value, path: &str) -> Fallible<Node> {
        // A boolean schema, wherever a schema stands: true matches any value, as {} does; false matches nothing, which
        // a grammar cannot say.
        if let Value::Bool(any) = schema {
            return if *any { Ok(Node::Any) } else { fail(path, "false schema is not supported") };
        }
        if !schema.is_object() {
            return fail(path, "schema must be an object");
        }
        if let Some(reference) = schema.get("$ref") {
            return self.reference(reference, path);
        }
        // oneOf (or else anyOf) gives the alternatives, unless the schema has properties: then they are ignored, and
        // the schema is read as its object of those properties (not as JSON Schema, which would apply both).
        if schema.get("properties").is_none() {
            for key in ["oneOf", "anyOf"] {
                if let Some(alternatives) = schema.get(key) {
                    return Ok(Node::AnyOf(self.alternatives(alternatives, &format!("{path}/{key}"))?));
                }
            }
        }
        let kind = schema.get("type").filter(|kind| !kind.is_null());
        if let Some(Value::Array(kinds)) = kind {
            // {"type": ["a", "b"], ...} is {"anyOf": [{"type": "a", ...}, {"type": "b", ...}]}
            if kinds.is_empty() {
                return fail(path, "type must not be empty");
            }
            let mut alternatives = Vec::with_capacity(kinds.len());
            for (i, kind) in kinds.iter().enumerate() {
                let mut alternative = schema.clone();
                alternative["type"] = kind.clone();
                alternatives.push(self.node(&alternative, &format!("{path}/type/{i}"))?);
            }
            return Ok(Node::AnyOf(alternatives));
        }
        if let Some(value) = schema.get("const") {
            return Ok(Node::Const(value.clone()));
        }
        if let Some(values) = schema.get("enum") {
            return match values.as_array().filter(|values| !values.is_empty()) {
                Some(values) => Ok(Node::Enum(values.clone())),
                None => fail(path, "enum must be a non-empty array"),
            };
        }
        let kind = match kind {
            None => "",
            Some(Value::String(kind)) => kind.as_str(),
            Some(_) => return fail(path, "type must be a string or an array of strings"),
        };
        let has = |key: &str| schema.get(key).is_some();
        let has_properties =
            has("properties") || schema.get("additionalProperties").is_some_and(|more| *more != Value::Bool(true));
        let all_of = |reader: &mut Self| -> Fallible<Node> {
            Ok(Node::AllOf(reader.alternatives(&schema["allOf"], &format!("{path}/allOf"))?))
        };
        match kind {
            // Without a type, the keywords decide: `properties` makes an object, then `allOf`, `items` an array,
            // a string's keywords a string; anything else allows any value.
            "" if has_properties => self.object(schema, path),
            "" if has("allOf") => all_of(self),
            "" if has("items") || has("prefixItems") => self.array(schema, path),
            "" if has("pattern") || has("minLength") || has("maxLength") => Self::string(schema, path),
            "" if Self::format(schema, path)? != Format::None => Self::string(schema, path),
            "" => Ok(Node::Any),
            "object" if !has_properties && has("allOf") => all_of(self),
            "object" => self.object(schema, path),
            "string" if has("allOf") => all_of(self),
            "string" => Self::string(schema, path),
            "array" => self.array(schema, path),
            "integer" => Self::integer(schema, path),
            "number" => Ok(Node::Number),
            "boolean" => Ok(Node::Boolean),
            "null" => Ok(Node::Null),
            other => fail(path, format!("unrecognized type {other}")),
        }
    }
}

/// The white space allowed between tokens of JSON: nothing, one space, or one or two newlines followed by up to 20
/// spaces or tabs.
// As llama.cpp's `SPACE_RULE`.
const SPACE_RULE: &str = r#"| " " | "\n"{1,2} [ \t]{0,20}"#;

/// The built-in rule of this name: its text, and the built-in rules it uses.
///
/// The rules: `boolean`, `null`; `integral-part` is 0, or 1-9 then up to 15
/// digits; `decimal-part` 1 to 16 digits; `number` an optional `-`, an integral part, an optional `.` and decimal
/// part, an optional exponent (`[eE][-+]?` and an integral part); `integer`; `string` is `"`, characters, `"`, where
/// a character is any code point but `"`, `\\`, 0x7F and 0x00-0x1F, or a JSON escape; `value`, `object` and `array`
/// for any JSON; `date`, `time`, `date-time` and `uuid` for those formats.
// As llama.cpp's `PRIMITIVE_RULES` and `STRING_FORMAT_RULES`, so that grammars match.
fn builtin(name: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match name {
        "boolean" => (r#"("true" | "false")"#, &[]),
        "decimal-part" => ("[0-9]{1,16}", &[]),
        "integral-part" => ("[0] | [1-9] [0-9]{0,15}", &[]),
        "number" => (
            r#"("-"? integral-part) ("." decimal-part)? ([eE] [-+]? integral-part)?"#,
            &["integral-part", "decimal-part"],
        ),
        "integer" => (r#"("-"? integral-part)"#, &["integral-part"]),
        "value" => (
            "object | array | string | number | boolean | null",
            &["object", "array", "string", "number", "boolean", "null"],
        ),
        "object" => (
            r#""{" space ( string ":" space value ("," space string ":" space value)* )? space "}""#,
            &["string", "value"],
        ),
        "array" => (r#""[" space ( value ("," space value)* )? space "]""#, &["value"]),
        "uuid" => (
            r#""\"" [0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12} "\"""#,
            &[],
        ),
        "char" => (r#"[^"\\\x7F\x00-\x1F] | [\\] (["\\bfnrt] | "u" [0-9a-fA-F]{4})"#, &[]),
        "string" => (r#""\"" char* "\"""#, &["char"]),
        "null" => (r#""null""#, &[]),
        "date" => (r#"[0-9]{4} "-" ( "0" [1-9] | "1" [0-2] ) "-" ( "0" [1-9] | [1-2] [0-9] | "3" [0-1] )"#, &[]),
        "time" => (
            r#"([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ( "." [0-9]{3} )? ( "Z" | ( "+" | "-" ) ( [01] [0-9] | "2" [0-3] ) ":" [0-5] [0-9] )"#,
            &[],
        ),
        "date-time" => (r#"date "T" time"#, &["date", "time"]),
        "date-string" => (r#""\"" date "\"""#, &["date"]),
        "time-string" => (r#""\"" time "\"""#, &["time"]),
        "date-time-string" => (r#""\"" date-time "\"""#, &["date-time"]),
        _ => return None,
    })
}

/// A name a schema's own rule may not take: `root`, and the built-in rules'.
fn is_reserved(name: &str) -> bool {
    name == "root" || builtin(name).is_some()
}

/// `item` between `min` and `max` times (`i32::MAX`: any number), with `separator` between two when it is given. A
/// maximum below the minimum is read as the minimum: exactly `min` times.
fn repetition(item: &str, min: i32, max: i32, separator: &str) -> String {
    // UPSTREAM llama.cpp a9d9b7e28652 common/json-schema-to-grammar.cpp build_repetition (max_items = min_items)
    let max = max.max(min);
    let has_max = max != i32::MAX;
    if max == 0 {
        return String::new();
    }
    if min == 0 && max == 1 {
        return format!("{item}?");
    }
    if separator.is_empty() {
        return match (min, has_max) {
            (1, false) => format!("{item}+"),
            (0, false) => format!("{item}*"),
            (_, true) => format!("{item}{{{min},{max}}}"),
            (_, false) => format!("{item}{{{min},}}"),
        };
    }
    let more = repetition(
        &format!("({separator} {item})"),
        if min == 0 { 0 } else { min - 1 },
        if has_max { max - 1 } else { max },
        "",
    );
    let result = format!("{item} {more}");
    if min == 0 { format!("({result})?") } else { result }
}

fn digit_range(out: &mut String, from: u8, to: u8) {
    out.push('[');
    out.push(from as char);
    if from != to {
        out.push('-');
        out.push(to as char);
    }
    out.push(']');
}

fn more_digits(out: &mut String, min: i64, max: i64) {
    out.push_str("[0-9]");
    if min == max && min == 1 {
        return;
    }
    out.push_str(&format!("{{{min}"));
    if max != min {
        out.push_str(&format!(",{max}"));
    }
    out.push('}');
}

/// The integers written with as many digits as `from` and `to`, from the one to the other.
fn uniform_range(out: &mut String, from: &str, to: &str) {
    let (f, t) = (from.as_bytes(), to.as_bytes());
    let mut i = 0;
    while i < f.len() && i < t.len() && f[i] == t[i] {
        i += 1;
    }
    if i > 0 {
        out.push_str(&format!("\"{}\"", &from[..i]));
    }
    if i >= f.len() || i >= t.len() {
        return;
    }
    if i > 0 {
        out.push(' ');
    }
    let sub_len = f.len() - i - 1;
    if sub_len == 0 {
        out.push_str(&format!("[{}-{}]", f[i] as char, t[i] as char));
        return;
    }
    let (from_sub, to_sub) = (&from[i + 1..], &to[i + 1..]);
    let (zeros, nines) = ("0".repeat(sub_len), "9".repeat(sub_len));
    let mut to_reached = false;
    out.push('(');
    if from_sub == zeros {
        digit_range(out, f[i], t[i].wrapping_sub(1));
        out.push(' ');
        more_digits(out, sub_len as i64, sub_len as i64);
    } else {
        out.push_str(&format!("[{}] (", f[i] as char));
        uniform_range(out, from_sub, &nines);
        out.push(')');
        if f[i] < t[i].wrapping_sub(1) {
            out.push_str(" | ");
            if to_sub == nines {
                digit_range(out, f[i] + 1, t[i]);
                to_reached = true;
            } else {
                digit_range(out, f[i] + 1, t[i] - 1);
            }
            out.push(' ');
            more_digits(out, sub_len as i64, sub_len as i64);
        }
    }
    if !to_reached {
        out.push_str(" | ");
        digit_range(out, t[i], t[i]);
        out.push(' ');
        uniform_range(out, &zeros, to_sub);
    }
    out.push(')');
}

/// The integers from `min` to `max` (`i64::MIN` and `i64::MAX`: no bound), as alternatives of digit ranges, so
/// the grammar holds the value without arithmetic.
// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema-to-grammar.cpp `build_min_max_int`, step for step.
fn min_max_int(min: i64, max: i64, out: &mut String, decimals_left: i64, top_level: bool) -> Fallible<()> {
    let (has_min, has_max) = (min != i64::MIN, max != i64::MAX);
    let mut min = min;
    if has_min && has_max {
        if min < 0 && max < 0 {
            out.push_str("\"-\" (");
            min_max_int(max.wrapping_neg(), min.wrapping_neg(), out, decimals_left, true)?;
            out.push(')');
            return Ok(());
        }
        if min < 0 {
            out.push_str("\"-\" (");
            min_max_int(0, min.wrapping_neg(), out, decimals_left, true)?;
            out.push_str(") | ");
            min = 0;
        }
        let (mut min_s, max_s) = (min.to_string(), max.to_string());
        for digits in min_s.len()..max_s.len() {
            uniform_range(out, &min_s, &"9".repeat(digits));
            min_s = format!("1{}", "0".repeat(digits));
            out.push_str(" | ");
        }
        uniform_range(out, &min_s, &max_s);
        return Ok(());
    }
    let less_decimals = (decimals_left - 1).max(1);
    if has_min {
        if min < 0 {
            out.push_str("\"-\" (");
            min_max_int(i64::MIN, min.wrapping_neg(), out, decimals_left, false)?;
            out.push_str(") | [0] | [1-9] ");
            more_digits(out, 0, decimals_left - 1);
        } else if min == 0 {
            if top_level {
                out.push_str("[0] | [1-9] ");
                more_digits(out, 0, less_decimals);
            } else {
                more_digits(out, 1, decimals_left);
            }
        } else if min <= 9 {
            let c = b'0' + min as u8;
            let range_start = if top_level { b'1' } else { b'0' };
            if c > range_start {
                digit_range(out, range_start, c - 1);
                out.push(' ');
                more_digits(out, 1, less_decimals);
                out.push_str(" | ");
            }
            digit_range(out, c, b'9');
            out.push(' ');
            more_digits(out, 0, less_decimals);
        } else {
            let min_s = min.to_string();
            let (len, c) = (min_s.len() as i64, min_s.as_bytes()[0]);
            if c > b'1' {
                digit_range(out, if top_level { b'1' } else { b'0' }, c - 1);
                out.push(' ');
                more_digits(out, len, less_decimals);
                out.push_str(" | ");
            }
            digit_range(out, c, c);
            out.push_str(" (");
            let rest = min_s[1..].parse::<i64>().unwrap_or(0);
            min_max_int(rest, i64::MAX, out, less_decimals, false)?;
            out.push(')');
            if c < b'9' {
                out.push_str(" | ");
                digit_range(out, c + 1, b'9');
                out.push(' ');
                more_digits(out, len - 1, less_decimals);
            }
        }
        return Ok(());
    }
    if has_max {
        if max >= 0 {
            if top_level {
                out.push_str("\"-\" [1-9] ");
                more_digits(out, 0, less_decimals);
                out.push_str(" | ");
            }
            min_max_int(0, max, out, decimals_left, true)?;
        } else {
            out.push_str("\"-\" (");
            min_max_int(max.wrapping_neg(), i64::MAX, out, decimals_left, false)?;
            out.push(')');
        }
        return Ok(());
    }
    Err("At least one of min_value or max_value must be set".into())
}

/// `literal` as a GBNF literal: in quotes, with the characters a literal cannot hold escaped.
// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema-to-grammar.cpp format_literal.
pub fn format_literal(literal: &str) -> String {
    let mut out = String::with_capacity(literal.len() + 2);
    out.push('"');
    for c in literal.chars() {
        match c {
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            // The grammar's reader takes a zero byte for the end of the text, so a literal holding one is written
            // with an escape.
            '\0' => out.push_str("\\x00"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A JSON value as the literal of its compact text.
fn constant_rule(value: &Value) -> String {
    format_literal(&value.to_string())
}

/// `name` as a rule's name: each run of bytes a name cannot hold becomes one `-`.
// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema-to-grammar.cpp: its rule-name sanitising.
pub fn format_rule_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut in_invalid = false;
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b == b'-' {
            out.push(b as char);
            in_invalid = false;
        } else if !in_invalid {
            out.push('-');
            in_invalid = true;
        }
    }
    out
}

/// How long the escape at `pos` of a pattern is, when it is one GBNF has too (`parse_char`); 0 otherwise.
fn gbnf_escape_length(pattern: &[char], pos: usize) -> usize {
    if pos + 1 >= pattern.len() || pattern[pos] != '\\' {
        return 0;
    }
    let n_hex = match pattern[pos + 1] {
        'x' => 2,
        'u' => 4,
        'U' => 8,
        't' | 'r' | 'n' | '\\' | '"' | '[' | ']' | '-' => return 2,
        _ => return 0,
    };
    if pos + 2 + n_hex > pattern.len() || !pattern[pos + 2..pos + 2 + n_hex].iter().all(char::is_ascii_hexdigit) {
        return 0;
    }
    2 + n_hex
}

/// C's `std::stoi`: leading white space, a sign, then digits; `None` where it throws.
fn stoi(text: &str) -> Option<i32> {
    let text = text.trim_start_matches([' ', '\t', '\n', '\r', '\x0B', '\x0C']);
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let end = digits.bytes().position(|b| !b.is_ascii_digit()).unwrap_or(digits.len());
    let value: i64 = digits[..end].parse().ok()?;
    i32::try_from(if negative { -value } else { value }).ok()
}

/// Why a pattern has no rule.
enum PatternError {
    /// A regular expression with no grammar for it: a warning, and the string may be anything.
    Unsupported(String),
    /// Not a regular expression: an error.
    Invalid(String),
}

/// A piece of a pattern's sequence: its text, and whether that is a literal's (to be put in quotes).
type Piece = (String, bool);

fn to_rule((text, is_literal): &Piece) -> String {
    if *is_literal { format!("\"{text}\"") } else { text.clone() }
}

/// A pattern being turned into a rule.
// The state of llama.cpp's `_pattern_to_rule`.
struct Pattern<'p> {
    chars: Vec<char>,
    i: usize,
    paren_depth: usize,
    /// The rules made for what `{m,n}` repeats, by their text.
    sub_rule_ids: HashMap<String, String>,
    name: &'p str,
}

/// Characters that are syntax in a pattern, so that a literal run ends at them.
const NON_LITERAL: &[char] = &['|', '.', '(', ')', '[', ']', '{', '}', '*', '+', '?', '^', '$'];

/// Adds `rule` to `rules` under `name`, or under `name` with a number when another rule has that name. The name it
/// got.
fn add_rule(rules: &mut BTreeMap<String, String>, name: &str, rule: &str) -> String {
    let name = format_rule_name(name);
    if rules.get(&name).is_none_or(|existing| existing == rule) {
        rules.insert(name.clone(), rule.to_string());
        return name;
    }
    let mut i = 0;
    while rules.get(&format!("{name}{i}")).is_some_and(|existing| existing != rule) {
        i += 1;
    }
    let key = format!("{name}{i}");
    rules.insert(key.clone(), rule.to_string());
    key
}

/// The parts of an `allOf`, gathered to be one schema ([`Converter::visit_all_of`]).
#[derive(Default)]
struct Merged<'n> {
    refs: Option<&'n BTreeMap<String, Node>>,
    /// The names of the properties that must be there: those of the parts that are not alternatives.
    required: HashSet<&'n str>,
    properties: Vec<(&'n str, &'n Node)>,
    /// Each enum value met, as its rule, with how many times.
    enum_values: BTreeMap<String, usize>,
    /// The parts that are neither objects nor enums.
    leaves: Vec<&'n Node>,
}

impl<'n> Merged<'n> {
    /// Takes `part` in, through the `$ref`s that lead to it (`depth` of them so far).
    fn add(&mut self, part: &'n Node, is_required: bool, depth: usize) -> Fallible<()> {
        if depth >= RECURSIVE_LIMIT {
            return too_deep();
        }
        match part {
            Node::Ref(reference) => {
                if let Some(target) = self.refs.and_then(|refs| refs.get(reference)) {
                    self.add(target, is_required, depth + 1)?;
                }
            }
            Node::Object { properties, .. } => {
                for (name, schema, _) in properties {
                    self.properties.push((name, schema));
                    if is_required {
                        self.required.insert(name);
                    }
                }
            }
            Node::Enum(values) => {
                for value in values {
                    *self.enum_values.entry(constant_rule(value)).or_default() += 1;
                }
            }
            // Other parts are merged when they are required; an empty schema is skipped.
            Node::Any => {}
            leaf if is_required => self.leaves.push(leaf),
            _ => {}
        }
        Ok(())
    }
}

/// Turns schema nodes into rules.
// As llama.cpp's `common_chat_schema_converter`.
struct Converter<'a> {
    refs: &'a BTreeMap<String, Node>,
    /// The rules, by name: written out in the order of their names.
    rules: BTreeMap<String, String>,
    resolving: HashSet<String>,
    errors: Vec<String>,
    warnings: Vec<String>,
    depth: usize,
}

impl<'a> Converter<'a> {
    fn add_rule(&mut self, name: &str, rule: &str) -> String {
        add_rule(&mut self.rules, name, rule)
    }

    /// Adds the built-in rule `builtin_name` under `name`, and the built-in rules it uses.
    fn add_primitive(&mut self, name: &str, builtin_name: &str) -> String {
        let (content, deps) = builtin(builtin_name).expect("a built-in rule's name");
        let added = self.add_rule(name, content);
        for dep in deps {
            if !self.rules.contains_key(*dep) {
                self.add_primitive(dep, dep);
            }
        }
        added
    }

    fn visit_primitive(&mut self, rule_name: &str, kind: &str) -> String {
        self.add_primitive(if rule_name == "root" { "root" } else { kind }, kind)
    }

    fn union_rule<'n>(&mut self, name: &str, alternatives: &'n [Node]) -> Fallible<String>
    where
        'a: 'n,
    {
        let mut rules = Vec::with_capacity(alternatives.len());
        for (i, alternative) in alternatives.iter().enumerate() {
            let separator = if name.is_empty() { "alternative-" } else { "-" };
            rules.push(self.visit(alternative, &format!("{name}{separator}{i}"))?);
        }
        Ok(rules.join(" | "))
    }

    /// The rule of a string that matches `pattern`.
    ///
    /// A pattern must begin with `^` and end with `$`. One that does not, or uses what the converter does not
    /// support, is a warning, and the string then takes any text; one that is not a regular expression is an error.
    fn visit_pattern(&mut self, pattern: &str, name: &str) -> String {
        let snapshot = self.rules.clone();
        match self.pattern_to_rule(pattern, name) {
            Ok(rule) => rule,
            Err(PatternError::Unsupported(why)) => {
                self.rules = snapshot;
                self.warnings.push(format!("pattern {pattern} is not supported ({why}), accepting any string"));
                let string = self.add_primitive("string", "string");
                self.add_rule(name, &string)
            }
            Err(PatternError::Invalid(why)) => {
                self.rules = snapshot;
                self.errors.push(format!("Invalid pattern {pattern}: {why}"));
                String::new()
            }
        }
    }

    fn pattern_to_rule(&mut self, pattern: &str, name: &str) -> std::result::Result<String, PatternError> {
        let chars: Vec<char> = pattern.chars().collect();
        if chars.len() < 2 || chars[0] != '^' || chars[chars.len() - 1] != '$' {
            return Err(PatternError::Unsupported("not anchored with '^' and '$'".into()));
        }
        let mut state = Pattern {
            chars: chars[1..chars.len() - 1].to_vec(),
            i: 0,
            paren_depth: 0,
            sub_rule_ids: HashMap::new(),
            name,
        };
        let rule = to_rule(&self.pattern_sequence(&mut state)?);
        if state.paren_depth != 0 {
            return Err(PatternError::Invalid("unbalanced parentheses".into()));
        }
        Ok(self.add_rule(name, &format!("\"\\\"\" ({rule}) \"\\\"\"")))
    }

    /// The sequence of a pattern from where `p` is to the end of its group.
    // As llama.cpp's `transform`.
    fn pattern_sequence(&mut self, p: &mut Pattern) -> std::result::Result<Piece, PatternError> {
        use PatternError::{Invalid, Unsupported};
        // Joins the sequence, consecutive literals as one.
        fn join(seq: &[Piece]) -> Piece {
            let mut joined: Vec<Piece> = Vec::new();
            for piece in seq {
                match joined.last_mut() {
                    Some((text, true)) if piece.1 => text.push_str(&piece.0),
                    _ => joined.push(piece.clone()),
                }
            }
            (joined.iter().map(to_rule).collect::<Vec<_>>().join(" "), false)
        }
        let mut seq: Vec<Piece> = Vec::new();
        let length = p.chars.len();
        while p.i < length {
            let c = p.chars[p.i];
            match c {
                '.' => {
                    // Any character but a line's end: the converter is not made "dotall" for a schema.
                    seq.push((self.add_rule("dot", "[^\\x0A\\x0D]"), false));
                    p.i += 1;
                }
                '(' => {
                    p.i += 1;
                    if p.i < length && p.chars[p.i] == '?' {
                        if p.i + 1 < length && p.chars[p.i + 1] == ':' {
                            p.i += 2;
                        } else {
                            return Err(Unsupported("unsupported group syntax".into()));
                        }
                    }
                    p.paren_depth += 1;
                    if p.paren_depth > RECURSIVE_LIMIT {
                        return Err(Unsupported("pattern nesting too deep".into()));
                    }
                    let group = to_rule(&self.pattern_sequence(p)?);
                    seq.push((format!("({group})"), false));
                }
                ')' => {
                    p.i += 1;
                    if p.paren_depth == 0 {
                        return Err(Invalid("unbalanced parentheses".into()));
                    }
                    p.paren_depth -= 1;
                    return Ok(join(&seq));
                }
                '^' | '$' => return Err(Unsupported("anchor inside the pattern".into())),
                '[' => {
                    let mut class = String::from("[");
                    p.i += 1;
                    while p.i < length && p.chars[p.i] != ']' {
                        if p.chars[p.i] == '\\' {
                            let escape = gbnf_escape_length(&p.chars, p.i);
                            if escape == 0 {
                                let shown: String = p.chars[p.i..(p.i + 2).min(length)].iter().collect();
                                return Err(Unsupported(format!("unsupported escape in character class: {shown}")));
                            }
                            class.extend(&p.chars[p.i..p.i + escape]);
                            p.i += escape;
                        } else if p.chars[p.i] == '\0' {
                            // The grammar's reader takes a zero byte for the end of the text: written as an escape.
                            class.push_str("\\x00");
                            p.i += 1;
                        } else {
                            class.push(p.chars[p.i]);
                            p.i += 1;
                        }
                    }
                    if p.i >= length {
                        return Err(Invalid("unterminated character class".into()));
                    }
                    class.push(']');
                    p.i += 1;
                    seq.push((class, false));
                }
                '|' => {
                    seq.push(("|".into(), false));
                    p.i += 1;
                }
                '*' | '+' | '?' => {
                    let Some(last) = seq.last_mut() else { return Err(Invalid("nothing to repeat".into())) };
                    *last = (format!("{}{c}", to_rule(last)), false);
                    p.i += 1;
                }
                '{' => {
                    let mut inner = String::new();
                    p.i += 1;
                    while p.i < length && p.chars[p.i] != '}' {
                        inner.push(p.chars[p.i]);
                        p.i += 1;
                    }
                    if p.i >= length {
                        return Err(Unsupported("unterminated curly brackets".into()));
                    }
                    p.i += 1;
                    let numbers: Vec<&str> = inner.split(',').collect();
                    let bad_number = || Unsupported("invalid number in curly brackets".into());
                    let (min, max) = match numbers.as_slice() {
                        [both] => {
                            let n = stoi(both).ok_or_else(bad_number)?;
                            (n, n)
                        }
                        [min, max] => (
                            if min.is_empty() { 0 } else { stoi(min).ok_or_else(bad_number)? },
                            if max.is_empty() { i32::MAX } else { stoi(max).ok_or_else(bad_number)? },
                        ),
                        _ => return Err(Unsupported("wrong number of values in curly brackets".into())),
                    };
                    // A count below 0 is no count (it once became `{-1,-1}`, a grammar that does not load).
                    if min < 0 || max < 0 {
                        return Err(Unsupported(format!("a negative count in curly brackets: {{{inner}}}")));
                    }
                    let Some(last) = seq.last_mut() else { return Err(Invalid("nothing to repeat".into())) };
                    let item = if last.1 {
                        format!("\"{}\"", last.0)
                    } else {
                        // What is repeated gets a rule of its own, one for each text.
                        let count = p.sub_rule_ids.len() + usize::from(!p.sub_rule_ids.contains_key(&last.0));
                        let id = match p.sub_rule_ids.get(&last.0).filter(|id| !id.is_empty()) {
                            Some(id) => id.clone(),
                            None => self.add_rule(&format!("{}-{count}", p.name), &last.0),
                        };
                        p.sub_rule_ids.insert(last.0.clone(), id.clone());
                        id
                    };
                    *last = (repetition(&item, min, max, ""), false);
                }
                _ => {
                    let mut literal = String::new();
                    while p.i < length {
                        let at = p.chars[p.i];
                        if at == '\\' {
                            if p.i == length - 1 {
                                return Err(Invalid("trailing backslash".into()));
                            }
                            let next = p.chars[p.i + 1];
                            if NON_LITERAL.contains(&next) {
                                // Escaped in a regular expression, itself in a literal.
                                literal.push(next);
                                p.i += 2;
                            } else {
                                let escape = gbnf_escape_length(&p.chars, p.i);
                                if escape == 0 {
                                    return Err(Unsupported(format!("unsupported escape: \\{next}")));
                                }
                                literal.extend(&p.chars[p.i..p.i + escape]);
                                p.i += escape;
                            }
                        } else if at == '"' {
                            literal.push_str("\\\"");
                            p.i += 1;
                        } else if at == '\0' {
                            // As in a class: a zero byte is written as an escape.
                            literal.push_str("\\x00");
                            p.i += 1;
                        } else if !NON_LITERAL.contains(&at)
                            && (p.i == length - 1
                                || literal.is_empty()
                                || p.chars[p.i + 1] == '.'
                                || !NON_LITERAL.contains(&p.chars[p.i + 1]))
                        {
                            literal.push(at);
                            p.i += 1;
                        } else {
                            break;
                        }
                    }
                    if literal.is_empty() {
                        // Nothing was taken: a stray ']' or '}'.
                        return Err(Unsupported(format!("unsupported character: {c}")));
                    }
                    seq.push((literal, true));
                }
            }
        }
        Ok(join(&seq))
    }

    /// The rule of a JSON string that is none of `strings` (the names an object's own properties have): a tree
    /// of their characters, each level allowing any other character.
    fn not_strings(&mut self, strings: &[String]) -> Fallible<String> {
        #[derive(Default)]
        struct TrieNode {
            children: BTreeMap<char, usize>,
            ends_a_string: bool,
        }
        let mut nodes = vec![TrieNode::default()];
        for string in strings {
            let mut at = 0;
            for c in string.chars() {
                at = match nodes[at].children.get(&c) {
                    Some(&child) => child,
                    None => {
                        nodes.push(TrieNode::default());
                        let child = nodes.len() - 1;
                        nodes[at].children.insert(c, child);
                        child
                    }
                };
            }
            nodes[at].ends_a_string = true;
        }
        let char_rule = self.add_primitive("char", "char");
        fn level(nodes: &[TrieNode], at: usize, depth: usize, char_rule: &str, out: &mut String) -> Fallible<()> {
            if depth >= RECURSIVE_LIMIT {
                return Err(format!("JSON schema property name is longer than {RECURSIVE_LIMIT} chars"));
            }
            let node = &nodes[at];
            let mut rejects = String::new();
            for (n, (&c, &child)) in node.children.iter().enumerate() {
                rejects.push(c);
                if n > 0 {
                    out.push_str(" | ");
                }
                out.push_str(&format!("[{c}]"));
                if nodes[child].children.is_empty() {
                    out.push_str(&format!(" {char_rule}+"));
                } else {
                    out.push_str(" (");
                    level(nodes, child, depth + 1, char_rule, out)?;
                    out.push(')');
                }
            }
            if !node.children.is_empty() {
                out.push_str(&format!(" | [^\"{rejects}] {char_rule}*"));
            }
            Ok(())
        }
        let mut out = String::from("[\"] ( ");
        level(&nodes, 0, 0, &char_rule, &mut out)?;
        out.push_str(" )");
        if !nodes[0].ends_a_string {
            out.push('?');
        }
        out.push_str(" [\"]");
        Ok(out)
    }

    fn resolve_ref(&mut self, reference: &str) -> Fallible<String> {
        let fragment = reference.split_once('#').map_or(reference, |(_, fragment)| fragment);
        let mut ref_name = format!("ref{}", format_rule_name(fragment));
        if !self.rules.contains_key(&ref_name) && !self.resolving.contains(reference) {
            let refs = self.refs;
            let Some(target) = refs.get(reference) else {
                self.errors.push(format!("Unresolved $ref {reference}"));
                return Ok(String::new());
            };
            self.resolving.insert(reference.to_string());
            ref_name = self.visit(target, &ref_name)?;
            self.resolving.remove(reference);
        }
        Ok(ref_name)
    }

    /// The rule of an object with these properties (name, schema), of which `required` must be there.
    ///
    /// The required properties come first, then the optional ones, each in the order the schema writes them,
    /// separated by `,` and space. Space may stand after `{`, `[`, `:` and `,` and before `}` and `]`, not after a
    /// whole value.
    fn object_rule<'n>(
        &mut self,
        properties: &[(&'n str, &'n Node)],
        required: &HashSet<&str>,
        name: &str,
        additional: Option<&'n Node>,
    ) -> Fallible<String>
    where
        'a: 'n,
    {
        let prefix = if name.is_empty() { String::new() } else { format!("{name}-") };
        let (mut required_props, mut optional_props) = (Vec::new(), Vec::new());
        let mut kv_rules: HashMap<String, String> = HashMap::new();
        let mut names = Vec::new();
        for &(prop_name, schema) in properties {
            let prop_rule = self.visit(schema, &format!("{prefix}{prop_name}"))?;
            let key = format_literal(&Value::from(prop_name).to_string());
            let kv = self.add_rule(&format!("{prefix}{prop_name}-kv"), &format!("{key} space \":\" space {prop_rule}"));
            kv_rules.insert(prop_name.to_string(), kv);
            if required.contains(prop_name) {
                required_props.push(prop_name.to_string());
            } else {
                optional_props.push(prop_name.to_string());
            }
            names.push(prop_name.to_string());
        }
        if let Some(additional) = additional {
            let sub_name = format!("{prefix}additional");
            let value_rule = match additional {
                Node::Any => self.add_primitive("value", "value"),
                schema => self.visit(schema, &format!("{sub_name}-value"))?,
            };
            let key_rule = if names.is_empty() {
                self.add_primitive("string", "string")
            } else {
                let not_names = self.not_strings(&names)?;
                self.add_rule(&format!("{sub_name}-k"), &not_names)
            };
            let kv = self.add_rule(&format!("{sub_name}-kv"), &format!("{key_rule} \":\" space {value_rule}"));
            kv_rules.insert("*".into(), kv);
            optional_props.push("*".into());
        }
        if required_props.is_empty() && optional_props.is_empty() {
            return Ok("\"{\" space \"}\"".into());
        }
        // Each optional property after the first is a rule that names the next, so a grammar of more than
        // `RECURSION_LIMIT` of them could not be loaded anyway (its rules would chain too deep). Refused here, before
        // the conversion's recursion, and its rules, quadratic in their number, are made.
        if optional_props.len() > crate::RECURSION_LIMIT as usize {
            return Err(format!(
                "JSON schema object has {} optional properties; at most {} are supported",
                optional_props.len(),
                crate::RECURSION_LIMIT
            ));
        }
        let mut rule = String::from("\"{\" space ");
        for (i, prop) in required_props.iter().enumerate() {
            if i > 0 {
                rule.push_str(" \",\" space ");
            }
            rule.push_str(kv_rules.get(prop).map_or("", String::as_str));
        }
        if !optional_props.is_empty() {
            rule.push_str(" (");
            if !required_props.is_empty() {
                rule.push_str(" \",\" space ( ");
            }
            for i in 0..optional_props.len() {
                if i > 0 {
                    rule.push_str(" | ");
                }
                rule.push_str(&self.optional_from(&optional_props[i..], false, &kv_rules, &prefix));
            }
            if !required_props.is_empty() {
                rule.push_str(" )");
            }
            rule.push_str(" )?");
        }
        rule.push_str(" space \"}\"");
        Ok(rule)
    }

    /// The optional properties `keys` in their order, each there or not, once the first is there or (if
    /// `first_is_optional`) may be. `*` stands for any other property.
    // As llama.cpp's `get_recursive_refs`.
    fn optional_from(
        &mut self,
        keys: &[String],
        first_is_optional: bool,
        kv_rules: &HashMap<String, String>,
        prefix: &str,
    ) -> String {
        let Some(key) = keys.first() else { return String::new() };
        let kv = kv_rules.get(key).map_or("", String::as_str);
        let comma_ref = format!("( \",\" space {kv} )");
        let mut rule = match (first_is_optional, key == "*") {
            (true, true) => format!("{comma_ref}*"),
            (true, false) => format!("{comma_ref}?"),
            (false, true) => format!("{kv} {comma_ref}*"),
            (false, false) => kv.to_string(),
        };
        if keys.len() > 1 {
            let rest = self.optional_from(&keys[1..], true, kv_rules, prefix);
            rule.push(' ');
            rule.push_str(&self.add_rule(&format!("{prefix}{key}-rest"), &rest));
        }
        rule
    }

    /// `allOf` as one object: the properties of every part in one object; of an `anyOf` part,
    /// its alternatives' properties as optional ones. Enums are intersected, and integer ranges.
    fn visit_all_of<'n>(&mut self, children: &'n [Node], name: &str, rule_name: &str) -> Fallible<String>
    where
        'a: 'n,
    {
        let mut merged = Merged { refs: Some(self.refs), ..Merged::default() };
        for child in children {
            let (parts, is_required) = match child {
                Node::AnyOf(alternatives) => (alternatives.as_slice(), false),
                other => (std::slice::from_ref(other), true),
            };
            for part in parts {
                merged.add(part, is_required, 0)?;
            }
        }
        let Merged { required, properties, enum_values, leaves, .. } = merged;
        let in_all: Vec<&str> =
            enum_values.iter().filter(|(_, count)| **count == children.len()).map(|(rule, _)| rule.as_str()).collect();
        if !in_all.is_empty() {
            return Ok(self.add_rule(rule_name, &format!("({})", in_all.join(" | "))));
        }
        if properties.is_empty() && !leaves.is_empty() {
            if leaves.len() == 1 {
                return self.visit(leaves[0], name);
            }
            let all_numeric = leaves.iter().all(|leaf| matches!(leaf, Node::Integer { .. } | Node::Number));
            if all_numeric {
                let (mut low, mut high, mut any_integer) = (i64::MIN, i64::MAX, false);
                for leaf in &leaves {
                    if let Node::Integer { minimum, maximum } = leaf {
                        (low, high, any_integer) = (low.max(*minimum), high.min(*maximum), true);
                    }
                }
                if low > high {
                    return Err("allOf has an empty numeric range".into());
                }
                if any_integer {
                    return self.visit(&Node::Integer { minimum: low, maximum: high }, name);
                }
                return self.visit(leaves[0], name);
            }
        }
        let rule = self.object_rule(&properties, &required, name, None)?;
        Ok(self.add_rule(rule_name, &rule))
    }

    /// Adds the rules of `schema`, the first of them under `name` (the empty name is `root`). The name of its rule.
    fn visit<'n>(&mut self, schema: &'n Node, name: &str) -> Fallible<String>
    where
        'a: 'n,
    {
        self.depth += 1;
        let rule = if self.depth > RECURSIVE_LIMIT { too_deep() } else { self.visit_at(schema, name) };
        self.depth -= 1;
        rule
    }

    fn visit_at<'n>(&mut self, schema: &'n Node, name: &str) -> Fallible<String>
    where
        'a: 'n,
    {
        let rule_name = match name {
            "" => "root".to_string(),
            reserved if is_reserved(reserved) => format!("{reserved}-"),
            other => other.to_string(),
        };
        let sub_name = if name.is_empty() { String::new() } else { format!("{name}-") };
        Ok(match schema {
            Node::Ref(reference) => {
                let target = self.resolve_ref(reference)?;
                self.add_rule(&rule_name, &target)
            }
            Node::AnyOf(alternatives) => {
                let union = self.union_rule(name, alternatives)?;
                self.add_rule(&rule_name, &union)
            }
            Node::AllOf(children) => self.visit_all_of(children, name, &rule_name)?,
            Node::Const(value) => self.add_rule(&rule_name, &constant_rule(value)),
            Node::Enum(values) => {
                let values: Vec<String> = values.iter().map(constant_rule).collect();
                self.add_rule(&rule_name, &format!("({})", values.join(" | ")))
            }
            Node::Object { properties, additional } => {
                if properties.is_empty() && matches!(additional.as_deref(), Some(Node::Any)) {
                    let object = self.add_primitive("object", "object");
                    return Ok(self.add_rule(&rule_name, &object));
                }
                let listed: Vec<(&str, &Node)> =
                    properties.iter().map(|(name, node, _)| (name.as_str(), node)).collect();
                let required: HashSet<&str> =
                    properties.iter().filter(|(_, _, required)| *required).map(|(name, _, _)| name.as_str()).collect();
                let rule = self.object_rule(&listed, &required, name, additional.as_deref())?;
                self.add_rule(&rule_name, &rule)
            }
            Node::Tuple(items) => {
                let mut rule = String::from("\"[\" space ");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        rule.push_str(" \",\" space ");
                    }
                    rule.push_str(&self.visit(item, &format!("{sub_name}tuple-{i}"))?);
                }
                rule.push_str(" space \"]\"");
                self.add_rule(&rule_name, &rule)
            }
            Node::Array { items, min_items, max_items } => {
                if matches!(**items, Node::Any) && *min_items == 0 && *max_items < 0 {
                    return Ok(self.visit_primitive(&rule_name, "array"));
                }
                let item = self.visit(items, &format!("{sub_name}item"))?;
                let max = if *max_items < 0 { i32::MAX } else { *max_items };
                let items = repetition(&item, *min_items, max, "\",\" space");
                self.add_rule(&rule_name, &format!("\"[\" space {items} space \"]\""))
            }
            Node::String { pattern, format, min_length, max_length } => {
                if !pattern.is_empty() {
                    return Ok(self.visit_pattern(pattern, &rule_name));
                }
                match format {
                    Format::Uuid => return Ok(self.visit_primitive(&rule_name, "uuid")),
                    Format::None => {}
                    dated => {
                        let builtin_name = match dated {
                            Format::Date => "date-string",
                            Format::Time => "time-string",
                            _ => "date-time-string",
                        };
                        let rule = self.add_primitive(builtin_name, builtin_name);
                        return Ok(self.add_rule(&rule_name, &rule));
                    }
                }
                if *min_length > 0 || *max_length >= 0 {
                    let char_rule = self.add_primitive("char", "char");
                    let max = if *max_length < 0 { i32::MAX } else { *max_length };
                    let chars = repetition(&char_rule, *min_length, max, "");
                    return Ok(self.add_rule(&rule_name, &format!("\"\\\"\" {chars} \"\\\"\"")));
                }
                self.visit_primitive(&rule_name, "string")
            }
            Node::Integer { minimum, maximum } => {
                if *minimum == i64::MIN && *maximum == i64::MAX {
                    return Ok(self.visit_primitive(&rule_name, "integer"));
                }
                let mut out = String::from("(");
                min_max_int(*minimum, *maximum, &mut out, 16, true)?;
                out.push(')');
                self.add_rule(&rule_name, &out)
            }
            Node::Number => self.visit_primitive(&rule_name, "number"),
            Node::Boolean => self.visit_primitive(&rule_name, "boolean"),
            Node::Null => self.visit_primitive(&rule_name, "null"),
            Node::Any => {
                let value = self.add_primitive("value", "value");
                self.add_rule(&rule_name, &value)
            }
        })
    }
}

/// A JSON schema as a grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaGrammar {
    /// The grammar's text (GBNF), a rule a line in the order of the rules' names; its start rule is `root`.
    pub gbnf: String,
    /// What of the schema the grammar does not hold a text to: patterns with no grammar for them, each of which
    /// lets its string be any string.
    pub warnings: Vec<String>,
}

/// Whether `node` allows a JSON string. A `$ref` that leads back to itself is taken as not a string, to be safe.
// As llama.cpp's `common_chat_schema::may_be_string`.
fn node_may_be_string(node: &Node, refs: &BTreeMap<String, Node>, visiting: &mut Vec<String>) -> bool {
    match node {
        Node::String { .. } => true,
        Node::Const(value) => value.is_string(),
        Node::Enum(values) => values.iter().any(Value::is_string),
        Node::Ref(reference) => {
            if visiting.len() >= RECURSIVE_LIMIT || visiting.contains(reference) {
                return false;
            }
            let Some(target) = refs.get(reference) else { return false };
            visiting.push(reference.clone());
            let allowed = node_may_be_string(target, refs, visiting);
            visiting.pop();
            allowed
        }
        Node::AnyOf(children) => children.iter().any(|child| node_may_be_string(child, refs, visiting)),
        // Every part must allow a string; an empty schema constrains nothing.
        Node::AllOf(children) => {
            let constraining: Vec<&Node> = children.iter().filter(|child| !matches!(child, Node::Any)).collect();
            !constraining.is_empty() && constraining.iter().all(|child| node_may_be_string(child, refs, visiting))
        }
        _ => false,
    }
}

/// The kinds of JSON value a schema allows.
// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema.cpp common_chat_schema::type_set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Types(u8);

impl Types {
    /// `null`.
    pub const NULL: Types = Types(1);
    /// `true` and `false`.
    pub const BOOLEAN: Types = Types(2);
    /// A number with a fraction or an exponent.
    pub const NUMBER: Types = Types(4);
    /// A whole number.
    pub const INTEGER: Types = Types(8);
    /// A string.
    pub const STRING: Types = Types(16);
    /// An array.
    pub const ARRAY: Types = Types(32);
    /// An object.
    pub const OBJECT: Types = Types(64);
    const ALL: Types = Types(127);

    /// Whether values of `kind` are allowed.
    pub fn has(self, kind: Types) -> bool {
        self.0 & kind.0 != 0
    }

    /// Whether values of `kind` and no others are allowed.
    pub fn is_only(self, kind: Types) -> bool {
        self.0 == kind.0
    }

    fn of(value: &Value) -> Types {
        match value {
            Value::Null => Types::NULL,
            Value::Bool(_) => Types::BOOLEAN,
            Value::Number(n) if n.is_f64() => Types::NUMBER,
            Value::Number(_) => Types::INTEGER,
            Value::String(_) => Types::STRING,
            Value::Array(_) => Types::ARRAY,
            Value::Object(_) => Types::OBJECT,
        }
    }
}

/// The kinds of value `node` allows. A `$ref` that leads back to itself adds none, to be safe.
fn node_types(node: &Node, refs: &BTreeMap<String, Node>, visiting: &mut Vec<String>) -> Types {
    match node {
        Node::Any => Types::ALL,
        Node::Null => Types::NULL,
        Node::Boolean => Types::BOOLEAN,
        Node::Number => Types(Types::NUMBER.0 | Types::INTEGER.0),
        Node::Integer { .. } => Types::INTEGER,
        Node::String { .. } => Types::STRING,
        Node::Array { .. } | Node::Tuple(_) => Types::ARRAY,
        Node::Object { .. } => Types::OBJECT,
        Node::Const(value) => Types::of(value),
        Node::Enum(values) => Types(values.iter().fold(0, |all, value| all | Types::of(value).0)),
        Node::Ref(reference) => {
            if visiting.len() >= RECURSIVE_LIMIT || visiting.contains(reference) {
                return Types(0);
            }
            let Some(target) = refs.get(reference) else { return Types(0) };
            visiting.push(reference.clone());
            let types = node_types(target, refs, visiting);
            visiting.pop();
            types
        }
        Node::AnyOf(children) => Types(children.iter().fold(0, |all, child| all | node_types(child, refs, visiting).0)),
        Node::AllOf(children) => {
            Types(children.iter().fold(Types::ALL.0, |all, child| all & node_types(child, refs, visiting).0))
        }
    }
}

/// The schema inside `document` that `path` leads to, member by member (the document itself for no path).
fn value_at<'v>(document: &'v Value, path: &[String]) -> Option<&'v Value> {
    path.iter().try_fold(document, |at, member| at.get(member))
}

/// Whether the schema at `path` of `document` allows a JSON string, so that a format which writes a string value as
/// plain text (without JSON's quotes) may write this value that way. `false` for a schema that cannot be read.
pub fn may_be_string(document: &Value, path: &[String]) -> bool {
    let mut reader = Reader { root: document, refs: BTreeMap::new(), reading: BTreeSet::new(), depth: 0 };
    match value_at(document, path).map(|schema| reader.node(schema, "#")) {
        Some(Ok(node)) => node_may_be_string(&node, &reader.refs, &mut Vec::new()),
        _ => false,
    }
}

/// A schema read once, to be followed part by part by a format that writes a value's parts in a form of its own (for
/// example nested elements, one for each property and each item, as some models write tool-call arguments). A part
/// is named by the way to it from the root: the number of an alternative, of a property, or 0 for an array's items.
// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema.cpp common_chat_schema_document.
#[derive(Debug, Clone)]
pub struct Tree {
    root: Node,
    refs: BTreeMap<String, Node>,
}

/// What a part of a [`Tree`] is, as a format that writes parts as elements needs to know it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Shape {
    /// A value that may be a string: written as text ("A string accepts anything, so a union with a string
    /// alternative is a string").
    Text,
    /// One of this many alternatives.
    AnyOf(usize),
    /// An object with these properties (name, whether it is required); there is at least one.
    Object(Vec<(String, bool)>),
    /// An array.
    Array,
    /// Anything else: written as JSON.
    Value,
}

impl Tree {
    /// Reads `document`. `None` for a schema that cannot be read.
    pub fn read(document: &Value) -> Option<Tree> {
        let mut reader = Reader { root: document, refs: BTreeMap::new(), reading: BTreeSet::new(), depth: 0 };
        let root = reader.node(document, "#").ok()?;
        Some(Tree { root, refs: reader.refs })
    }

    /// The part `path` leads to. A `$ref` is not followed: the part is the reference.
    fn at(&self, path: &[usize]) -> Option<&Node> {
        path.iter().try_fold(&self.root, |node, &place| match node {
            Node::AnyOf(children) => children.get(place),
            Node::Object { properties, .. } => properties.get(place).map(|(_, node, _)| node),
            Node::Array { items, .. } if place == 0 => Some(items.as_ref()),
            _ => None,
        })
    }

    /// What the part at `path` is; [`Shape::Value`] for a path that leads nowhere.
    pub fn shape(&self, path: &[usize]) -> Shape {
        let Some(node) = self.at(path) else { return Shape::Value };
        if node_may_be_string(node, &self.refs, &mut Vec::new()) {
            return Shape::Text;
        }
        match node {
            Node::AnyOf(children) => Shape::AnyOf(children.len()),
            Node::Object { properties, .. } if !properties.is_empty() => {
                Shape::Object(properties.iter().map(|(name, _, required)| (name.clone(), *required)).collect())
            }
            Node::Array { .. } => Shape::Array,
            _ => Shape::Value,
        }
    }

    /// The root's properties (name, whether it is required), where the root is an object; they may be none.
    pub fn root_properties(&self) -> Option<Vec<(String, bool)>> {
        match &self.root {
            Node::Object { properties, .. } => {
                Some(properties.iter().map(|(name, _, required)| (name.clone(), *required)).collect())
            }
            _ => None,
        }
    }
}

/// A part of a [`Tree`], to walk the schema kind by kind: for a grammar that follows a schema but writes its values
/// in a form other than JSON.
#[derive(Debug, Clone, Copy)]
pub struct Part<'t> {
    node: &'t Node,
    tree: &'t Tree,
}

/// What a [`Part`] is.
#[derive(Debug, Clone)]
pub enum View<'t> {
    /// A `$ref`: its target and the target's identity (the same for every reference to it), or `None` when the
    /// reference leads nowhere.
    Ref(Option<(Part<'t>, usize)>),
    /// `anyOf` (or `oneOf`, or a list of types).
    AnyOf(Vec<Part<'t>>),
    /// `allOf`.
    AllOf(Vec<Part<'t>>),
    /// An array whose items are all the part given (anything, when the schema says nothing).
    Array(Part<'t>),
    /// An array of these items in order (`prefixItems`, or `items` as a list).
    Tuple(Vec<Part<'t>>),
    /// An object: its properties (name, schema, whether it is required) in the order they are written, and whether
    /// other properties are allowed.
    Object {
        /// The properties.
        properties: Vec<(&'t str, Part<'t>, bool)>,
        /// Whether properties beyond those are allowed.
        additional: bool,
    },
    /// Any other kind: a value of its own (anything, a constant, an enum, a null, a boolean, a number, a string).
    Other,
}

impl<'t> Part<'t> {
    /// What this part is.
    pub fn view(self) -> View<'t> {
        let part = |node: &'t Node| Part { node, tree: self.tree };
        match self.node {
            Node::Ref(reference) => {
                View::Ref(self.tree.refs.get(reference).map(|target| (part(target), target as *const Node as usize)))
            }
            Node::AnyOf(children) => View::AnyOf(children.iter().map(part).collect()),
            Node::AllOf(children) => View::AllOf(children.iter().map(part).collect()),
            Node::Array { items, .. } => View::Array(part(items)),
            Node::Tuple(items) => View::Tuple(items.iter().map(part).collect()),
            Node::Object { properties, additional } => View::Object {
                properties: properties
                    .iter()
                    .map(|(name, node, required)| (name.as_str(), part(node), *required))
                    .collect(),
                additional: additional.is_some(),
            },
            _ => View::Other,
        }
    }
}

impl Tree {
    /// The schema's root, to walk it.
    pub fn root(&self) -> Part<'_> {
        Part { node: &self.root, tree: self }
    }
}

/// One property of an object schema ([`properties`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Property {
    /// The property's name.
    pub name: String,
    /// Whether the object must have it.
    pub required: bool,
    /// The kinds of value it may have.
    pub types: Types,
    /// Whether it may be a string: a value a model may write as plain text.
    pub may_be_string: bool,
}

/// The properties of `schema` in the order they are written, when it reads as an object; none otherwise (a tool's
/// parameters, for example, each with what it may hold).
// UPSTREAM llama.cpp f6d944f6d5d3 common/parsers/parsers.cpp foreach_parameter.
pub fn properties(schema: &Value) -> Vec<Property> {
    let mut reader = Reader { root: schema, refs: BTreeMap::new(), reading: BTreeSet::new(), depth: 0 };
    let Ok(Node::Object { properties, .. }) = reader.node(schema, "#") else { return Vec::new() };
    (properties.iter())
        .map(|(name, node, required)| Property {
            name: name.clone(),
            required: *required,
            types: node_types(node, &reader.refs, &mut Vec::new()),
            may_be_string: node_may_be_string(node, &reader.refs, &mut Vec::new()),
        })
        .collect()
}

/// A character as an item of a character class, whatever it is: itself for a letter or a digit, else by its number.
fn class_item(c: char) -> String {
    match c as u32 {
        _ if c.is_ascii_alphanumeric() => c.to_string(),
        n @ 0..=0xFF => format!("\\x{n:02X}"),
        n @ 0x100..=0xFFFF => format!("\\u{n:04X}"),
        n => format!("\\U{n:08X}"),
    }
}

/// A grammar put together from schemas and from rules written by hand: each schema's rules under a name of its own,
/// beside rules for the text that stands around the JSON.
///
/// ```
/// use serde_json::json;
/// use tensgrammar::json_schema::{Builder, format_literal};
///
/// let mut builder = Builder::new();
/// let arguments = builder.add_schema("arguments", &json!({"type": "object"}))?;
/// builder.add_rule("root", &format!("{} {arguments} {}", format_literal("<call>"), format_literal("</call>")));
/// let grammar = builder.finish();
/// assert!(grammar.gbnf.contains("root ::= "));
/// # Ok::<(), tensgrammar::Error>(())
/// ```
// UPSTREAM llama.cpp f6d944f6d5d3 common/json-schema-to-grammar.cpp build_grammar, common_grammar_builder.
#[derive(Debug, Clone)]
pub struct Builder {
    rules: BTreeMap<String, String>,
    warnings: Vec<String>,
}

impl Default for Builder {
    fn default() -> Self {
        Builder::new()
    }
}

impl Builder {
    /// A grammar with the `space` rule alone.
    pub fn new() -> Self {
        Builder { rules: BTreeMap::from([("space".to_string(), SPACE_RULE.to_string())]), warnings: Vec::new() }
    }

    /// Adds `rule` (the text after `::=`) under `name`, or under `name` with a number when another rule has that
    /// name. The name it got.
    pub fn add_rule(&mut self, name: &str, rule: &str) -> String {
        add_rule(&mut self.rules, name, rule)
    }

    /// Adds the rules of `schema`, the first of them under `name` (and the others under names that start with it;
    /// `root` for the grammar's start rule). The name of the schema's rule.
    ///
    /// # Errors
    ///
    /// As [`convert`].
    pub fn add_schema(&mut self, name: &str, schema: &Value) -> Result<String> {
        self.add_schema_at(name, schema, &[])
    }

    /// [`Builder::add_schema`] for the schema inside `document` that `path` leads to, member by member (one property
    /// of an object schema is `["properties", NAME]`); its `$ref`s are the document's.
    ///
    /// # Errors
    ///
    /// As [`convert`]; and for a path that leads nowhere.
    pub fn add_schema_at(&mut self, name: &str, document: &Value, path: &[String]) -> Result<String> {
        let failed = |why: String| Error::Schema(format!("JSON schema conversion failed:\n{why}"));
        let schema = value_at(document, path).ok_or_else(|| failed(format!("no schema at {}", path.join("/"))))?;
        let mut reader = Reader { root: document, refs: BTreeMap::new(), reading: BTreeSet::new(), depth: 0 };
        let root = reader.node(schema, "#").map_err(failed)?;
        let mut converter = Converter {
            refs: &reader.refs,
            rules: std::mem::take(&mut self.rules),
            resolving: HashSet::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            depth: 0,
        };
        let rule = converter.visit(&root, if name == "root" { "" } else { name });
        self.rules = std::mem::take(&mut converter.rules);
        self.warnings.append(&mut converter.warnings);
        let rule = rule.map_err(failed)?;
        if !converter.errors.is_empty() {
            return Err(failed(converter.errors.join("\n")));
        }
        Ok(rule)
    }

    /// [`Builder::add_schema`] for the part of `document` that `nodes` leads to in its [`Tree`].
    ///
    /// # Errors
    ///
    /// As [`convert`]; and for a way that leads nowhere.
    pub fn add_schema_node(&mut self, name: &str, document: &Value, nodes: &[usize]) -> Result<String> {
        let failed = |why: String| Error::Schema(format!("JSON schema conversion failed:\n{why}"));
        let tree = Tree::read(document).ok_or_else(|| failed("the schema cannot be read".into()))?;
        let node = tree.at(nodes).ok_or_else(|| failed(format!("no schema at {nodes:?}")))?;
        let mut converter = Converter {
            refs: &tree.refs,
            rules: std::mem::take(&mut self.rules),
            resolving: HashSet::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            depth: 0,
        };
        let rule = converter.visit(node, if name == "root" { "" } else { name });
        self.rules = std::mem::take(&mut converter.rules);
        self.warnings.append(&mut converter.warnings);
        let rule = rule.map_err(failed)?;
        if !converter.errors.is_empty() {
            return Err(failed(converter.errors.join("\n")));
        }
        Ok(rule)
    }

    /// Adds rules for any text that does not hold `end`, the first under a name that starts with `name`. The
    /// name of that rule.
    ///
    /// A rule for each number of `end`'s characters that the text so far ends with: the next character leads to
    /// the rule of the number it makes, and the one that would complete `end` is not allowed. For free text that
    /// ends at a marker, such as a model's reasoning that ends at the first `</think>`.
    // UPSTREAM llama.cpp f6d944f6d5d3: its `until` rules in the chat layer's grammars.
    pub fn add_until(&mut self, name: &str, end: &str) -> String {
        let end: Vec<char> = end.chars().collect();
        let mut base = format_rule_name(name);
        while self.rules.keys().any(|rule| rule.starts_with(&base)) {
            base.push('x');
        }
        let rule_name = |matched: usize| if matched == 0 { base.clone() } else { format!("{base}-{matched}") };
        // How many of `end`'s characters the text ends with once `c` follows `matched` of them.
        let after = |matched: usize, c: char| -> usize {
            let mut text: Vec<char> = end[..matched].to_vec();
            text.push(c);
            (1..=text.len().min(end.len())).rev().find(|&n| text.ends_with(&end[..n])).unwrap_or(0)
        };
        let mut letters: Vec<char> = end.clone();
        letters.sort_unstable();
        letters.dedup();
        for matched in 0..end.len().max(1) {
            let mut alternatives = vec![String::new()];
            let mut named = String::new();
            for &c in &letters {
                let next = after(matched, c);
                if next == 0 {
                    continue;
                }
                named.push_str(&class_item(c));
                if next < end.len() {
                    alternatives.push(format!("[{}] {}", class_item(c), rule_name(next)));
                }
            }
            let others = if named.is_empty() { ".".to_string() } else { format!("[^{named}]") };
            alternatives.push(format!("{others} {}", rule_name(0)));
            self.rules.insert(rule_name(matched), alternatives.join(" | "));
        }
        rule_name(0)
    }

    /// The grammar: its text, a rule a line in the order of the rules' names, and the warnings of its schemas.
    pub fn finish(self) -> SchemaGrammar {
        let gbnf = self.rules.iter().map(|(name, rule)| format!("{name} ::= {rule}\n")).collect();
        SchemaGrammar { gbnf, warnings: self.warnings }
    }
}

/// The grammar of the JSON texts that `schema` allows.
///
/// # Errors
///
/// [`Error::Schema`], saying why, when the schema cannot be read or converted: it is not an object, a `$ref` leaves
/// the document or names nothing, a keyword has a value of the wrong kind, a pattern is not a regular expression,
/// the schema nests deeper than 128 levels.
pub fn convert(schema: &Value) -> Result<SchemaGrammar> {
    let mut builder = Builder::new();
    builder.add_schema("root", schema)?;
    Ok(builder.finish())
}
