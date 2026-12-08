# tensgrammar

Grammars that hold a language model to a form. Write the form as a grammar in GBNF, or give a JSON schema, and
tensgrammar tells you, at each step of generation, which tokens may come next; mask the rest and the model can only
write text the grammar allows.

One of the [tenslib](https://github.com/tenslib) libraries for running language models in Rust.

- **Grammars:** rules, literals, character classes, groups, repetitions (`* + ? {m,n}`) and tokens named by id or by
  their text. A grammar that cannot work (a missing rule, left recursion, limits passed) is refused with a message
  that says what and where.
- **Matching:** a `Matcher` follows text a code point at a time, or a model's tokens, including tokens whose text
  ends partway through a character. It answers whether a token may come next, masks a vocabulary's logits in one
  call, and says when the text is complete.
- **JSON schemas:** `json_schema` turns a schema into a grammar: types, objects with required and optional
  properties, arrays and tuples, `enum` and `const`, `anyOf`/`oneOf`/`allOf`, `$ref`, integer bounds, string lengths,
  patterns and formats (date, time, date-time, uuid).
- **Small:** pure Rust, no `unsafe`, one dependency (serde_json).

```toml
[dependencies]
tensgrammar = "0.2"
serde_json = "1"         # for JSON schemas, as in the example
```

```rust
use std::sync::Arc;
use tensgrammar::Grammar;

let grammar = Arc::new(Grammar::parse(r#"root ::= "yes" | "no""#, None)?);
assert!(grammar.check("yes").is_ok());
let mut matcher = grammar.matcher();
matcher.accept_text("ye")?;
assert!(!matcher.complete());

let schema = serde_json::json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
let (grammar, _warnings) = Grammar::from_json_schema(&schema)?;
assert!(Arc::new(grammar).check(r#"{"n": 42}"#).is_ok());
```

For generation, make a `Vocabulary` from each token's text and the tokens that end a turn, then at each step call
`Matcher::mask` on the logits (or `Matcher::allows` per token) and `Matcher::accept` with the token drawn. A grammar
that names tokens by their text (`<think>`) needs the model's tokenizer to read them: anything that implements
`TokenText`.

Errors are `tensgrammar::Error`: `Invalid` for text that is not a grammar or does not load, `Schema` for a JSON schema
that cannot be converted, `NotAllowed` for text or a token the grammar does not allow. (`Grammar::check`, a yes or
no, instead gives the position where the text stops fitting.)

## Compatibility

GBNF is a grammar notation for holding a language model's output to a form. tensgrammar gives the results of
llama.cpp, where the notation began: a grammar allows the same text and the same tokens, and a JSON schema converts
to the same grammar, so existing grammars and schemas work unchanged. NOTICE.md credits the code this follows.

## Alternatives

If you do not need GBNF or these exact results, [llguidance](https://github.com/guidance-ai/llguidance) is a mature
Rust engine with its own Lark-style grammars, regular expressions and JSON schemas, and
[XGrammar](https://github.com/mlc-ai/xgrammar) is a C++ engine with Rust bindings.

## Checks

```bash
make check                       # formatting, clippy, docs and tests
```

CI runs the same for each push and pull request.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
