# Commenting standard

How tensgrammar's code is commented.

The people who maintain this code may never have read llama.cpp's grammar code or the JSON Schema standard.
Someone who knows Rust should be able to understand the code from its comments: what each piece is for, why it is
shaped the way it is, and which outside code it follows. The compiler checks some of these rules (see "Lints"
below). The rest is up to review.

## 1. Every file starts with a module header

Use a `//!` block at the top of each file:

```rust
//! # JSON schema to GBNF
//!
//! A JSON schema says what a JSON value may be; this turns one into a grammar whose strings are the JSON texts the
//! schema allows, so that a model can be held to it.
//!
//! ```text
//!   {"type": "object", ...}  -> convert ->  root ::= "{" space name-kv space "}"  ...
//! ```
```

The header says:

1. What the module is for, in plain English.
2. Where it sits in the flow. Use a small ASCII diagram for the larger modules.
3. What it deliberately does **not** do, so readers don't go looking for it here.

## 2. Every public item has a doc comment

Use `///` doc comments that cover:

- **Purpose**: one sentence first; `cargo doc` uses it as the summary.
- **What the caller must know**: what a value means (a code point or a token id; a position in code points or in
  bytes), and what state an object is left in.
- **`# Errors`** for every function that returns `Result`: which errors and when.
- **`# Panics`** if the function can panic, and why that can only happen through a programming error.
- **`# Examples`** where a short example makes the use clearer than prose.

Doc comments describe behaviour for the library's users. Where the code follows another project, that goes in a plain
comment (rule 3), not in the documentation.

Private items get comments when their purpose is not obvious from their name and the module header.

## 3. Upstream citations name the source and its commit

When code follows upstream code, name it, pinned to a commit, in a plain `//` comment beside the code, so a
maintainer can open the same lines:

```rust
/// The last symbol of `rule`, repeated `min` to `max` times. `S{m,n}` is `m` copies of `S` followed by `n - m`
/// optional copies, each nested in the one before.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp handle_repetitions.
fn repeat(...)
```

State the behaviour itself in the doc comment as well: the reader should not need the upstream source to know what
the code does. Where something is derived rather than stated upstream, say so. NOTICE.md credits what is followed.

## 4. Our own decisions are marked

When we choose between reasonable options, and no upstream source makes the choice, write it down:

```rust
// DECISION: the matcher's table of steps hashes its keys with one multiplication, not the standard library's
// hasher, whose protection against chosen keys cost most of the time of masking a vocabulary (a million look-ups
// for 150,000 tokens). The keys are the matcher's own numbers, never input an attacker chooses.
```

Give the reason and the alternative we rejected. A later maintainer can then revisit the decision knowing what was
weighed.

## 5. No `unsafe`

The crate forbids `unsafe` code (`unsafe_code = "forbid"` in `Cargo.toml`). A change that seems to need it is a
reason to talk first.

## 6. Tone

- Write in full sentences, for a reader who is new to the subject.
- Explain *why*. Don't repeat *what* the next line of code already says.
- Define a term the first time a file uses it (for example, "a *reading* is one way the text so far can be matched:
  a stack of places in the grammar still to come").
- Keep comments true. When you change the code, change the comment in the same commit.

## 7. ASCII only

Comments, documentation and Markdown files hold ASCII characters only.

- A diagram is drawn with `-`, `|`, `+`, `>` and `v`; an arrow is `->`.
- A character the code handles is written as Rust writes it in a literal, `\u{20ac}`, or by its code point, U+20AC.

Why: a character that looks like an ASCII one and is not (a minus sign, a curly quote, a non-breaking space) cannot be
told from it by eye, cannot be typed or searched for by the next maintainer, and makes code hosts warn that the file
"contains ambiguous Unicode characters".

Not covered: string literals and test data, which hold what the program reads and writes, and text a licence requires
word for word.

`make check` enforces it (`ascii`): a non-ASCII byte after a comment marker on a line of source, or anywhere in a
Markdown file, fails.

## 8. Lints

`Cargo.toml` sets these, and `make check` enforces them:

| lint | level | why |
|---|---|---|
| `missing_docs` | deny | every public item is documented |
| `unsafe_code` | forbid | rule 5 |
| `clippy::missing_errors_doc` | warn | rule 2, `# Errors` |
| `clippy::missing_panics_doc` | warn | rule 2, `# Panics` |

`make check` turns warnings into errors, so in practice all of them must be clean before a commit.
