# Changelog

## 0.2.0

The first public release.

- `Grammar`: grammars in GBNF read and checked. Literals, character classes, groups, repetitions, and tokens named by
  id or by their text. A grammar that cannot work is refused with a message saying what and where.
- `Matcher`: text followed a code point at a time, or a model's tokens, including tokens whose text ends partway
  through a character. `allows` and `mask` say which tokens may come next; `complete` says when the text may end.
- `json_schema`: JSON schemas turned into grammars: types, objects, arrays and tuples, `enum` and `const`,
  `anyOf`/`oneOf`/`allOf`, `$ref`, integer bounds, string lengths, patterns and formats.
- `Error` with three kinds: `Invalid`, `Schema` and `NotAllowed`.
- Results the same as llama.cpp's for the same grammar or schema.
