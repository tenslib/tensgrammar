# Notices

tensgrammar is under the MIT licence or the Apache License 2.0, at your option (LICENSE-MIT, LICENSE-APACHE). It
follows the code of another work under the MIT licence, whose notice below goes with it.

## llama.cpp

GBNF is llama.cpp's grammar language, and this library reads and matches it as llama.cpp's code does
(https://github.com/ggml-org/llama.cpp, `src/llama-grammar.cpp`), so that a grammar allows the same text and the
same tokens in both (`src/lib.rs`). Its JSON schema converter follows llama.cpp's (`common/json-schema.cpp` and
`common/json-schema-to-grammar.cpp`) function for function, so that a schema gives the same grammar, and its
built-in rules for JSON values and string formats are llama.cpp's (`src/json_schema.rs`). Each place cites the
llama.cpp commit and file it follows. llama.cpp's licence:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
