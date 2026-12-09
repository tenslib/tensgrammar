# Changelog

## 0.2.5

- `Matcher::next_chars`: the characters the text can go on with, where every reading's next element is a set of
  single characters (a JSON schema's punctuation, a key's next letter, the optional white space beside them); and
  `Matcher::forced`: the text that every continuation begins with. For proposing a reply's fixed parts to a model
  for it to check, as a draft model's tokens are checked.

## 0.2.4

- The JSON-schema converter takes a boolean schema wherever a schema may stand (a property, `items`, a member of
  `prefixItems`, `anyOf` or `oneOf`, a `$defs` entry, the root): `true` takes any value, as `{}` does; `false`, which
  takes nothing, is refused with a message saying so (it was refused as "schema must be an object").
- `oneOf` or `anyOf` beside `properties` is left out, and the schema is read as its object of those properties (it
  was read as the alternatives alone, which dropped the properties).

## 0.2.3

- A JSON schema whose minimum is above its maximum (`minItems` and `maxItems`, `minLength` and `maxLength`, `{m,n}`
  in a pattern) asks for exactly the minimum, where it gave a grammar that did not load or was wrong.
- `Matcher::allows` and `Matcher::mask` no longer let through a token that `Matcher::accept` then refuses, so a
  server that samples from the mask cannot fail on the token it drew. A token element (`<[id]>`, `!<[id]>`) takes a
  token only where the token begins: a token whose text runs on past one is refused by both (`allows` let it through
  before).
- A token that only token elements take, by its id, no longer leaves the end of its text (an unfinished UTF-8
  sequence) waiting for the next token: no reading read that text.
- The elements a grammar's repetitions copy have a budget of about 4 million (32 MiB): a short grammar that repeated
  a long literal 2000 times took hundreds of megabytes; it is now refused with the reason.
- The JSON-schema converter: a pattern's negative count (`a{-1}`) is refused with a warning that says so (it made a
  grammar that did not load), and a zero byte in a pattern is written as `\x00` (the grammar's reader took it for the
  end of the text).
- The documentation describes the library in its own terms.

## 0.2.1

- `Matcher::mask` is about ten times faster on a large vocabulary (150,000 tokens, a JSON schema: a median of 0.25 ms
  a mask where it was 2.8 ms, 5 ms at the slowest where it was 24 ms). The same tokens are allowed as before.
  - The grammar is asked about classes of code points it cannot tell apart, not about each code point.
  - The vocabulary is walked in the order of its tokens' code points, so tokens that share a refused beginning are
    passed over together.
  - What a matcher has worked out is kept as it moves on, and the mask of a set of readings it comes back to is
    answered from what it kept.
- `Vocabulary::from_pieces` sorts the vocabulary once (some tens of milliseconds for 150,000 tokens).
- Grammars and schemas from an untrusted caller:
  - the check for left recursion looks at each rule once (a few lines that each name the next twice took time
    exponential in their number);
  - repeated readings are taken out in time near their number, not its square;
  - an object schema with more optional properties than a grammar can chain (256) is refused before it is converted
    (ten thousand of them overflowed the stack);
  - a schema whose grammar cannot be loaded is `Error::Schema`, as documented, not `Error::Invalid`.
- `Matcher::accept`'s documentation says where it and `Matcher::allows` answer differently, as llama.cpp's do.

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
