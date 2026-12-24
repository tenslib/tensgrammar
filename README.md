# tensgrammar

Makes a language model stick to a format.

Say you want "yes" or "no", or JSON that fits a schema. You write that down as a grammar, and at each step tensgrammar tells you which
tokens the model may write next. Rule out the rest, and it can't write anything else.

It's one of the [tenslib](https://github.com/tenslib) libraries, a spare time project I started to learn how language models work.
It works on its own too.

- **Grammars in GBNF:** rules, text, sets of characters, groups, repeats (`* + ? {m,n}`), and tokens by number or by their text.
- **JSON schemas** turned into grammars for you: types, objects with required and optional properties, arrays and tuples, `enum`,
  `const`, `anyOf`, `oneOf`, `allOf`, `$ref`, limits on integers, string lengths, patterns, and formats (date, time, date-time, uuid).
- **Works with tokens as they really are,** including ones that stop halfway through a character.
- **Says what's wrong:** a grammar that can't work is refused, with a message saying what and where.
- **Small:** all Rust, no `unsafe` code, and it only needs serde_json.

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

## Using it with a model

1. Make a `Vocabulary` from the text of each token, and say which tokens end a reply.
2. At each step, call `Matcher::mask` on the model's scores. That rules out everything the grammar doesn't allow. (`Matcher::allows`
   checks one token.)
3. Pick a token, and tell the matcher with `Matcher::accept`.

If your grammar names tokens by their text (`<think>`), it needs the model's tokenizer to look them up. Anything that implements
`TokenText` will do.

You can get three kinds of `tensgrammar::Error`: `Invalid` (that isn't a working grammar), `Schema` (that schema can't be converted),
and `NotAllowed` (the grammar doesn't allow that text or token). `Grammar::check` is a plain yes or no, and gives the place where the
text stops fitting.

## Compared with others

GBNF comes from llama.cpp, and tensgrammar gives the same results: it allows the same text and tokens, and turns a JSON schema into
the same grammar. So anything you've already written should work as it is. [NOTICE.md](NOTICE.md) credits the code it follows.

If you don't need GBNF, two others are well worth a look. [llguidance](https://github.com/guidance-ai/llguidance) is a mature engine
in Rust, and [XGrammar](https://github.com/mlc-ai/xgrammar) is in C++ with Rust bindings.

## Working on it

`make check` runs everything: formatting, clippy, docs and tests.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
