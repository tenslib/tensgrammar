//! What can go wrong: text that is not a grammar (or one that does not load), a JSON schema that cannot be turned
//! into one, and text or a token that a grammar does not allow.

use std::fmt;

/// An error of this library. Each kind holds a message for a person, saying what went wrong and where; it is also
/// what the error displays.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The text is not a grammar, or is one that does not load: no rule `root`, a rule used and not defined, a rule
    /// that can begin with itself, limits passed, or a token written as text that the tokenizer does not read as one
    /// token.
    Invalid(String),
    /// A JSON schema that cannot be read or turned into a grammar.
    Schema(String),
    /// Text or a token that the grammar does not allow where the matcher is.
    NotAllowed(String),
}

/// The result of this library's fallible operations.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// The message: what went wrong, and where.
    pub fn message(&self) -> &str {
        match self {
            Error::Invalid(message) | Error::Schema(message) | Error::NotAllowed(message) => message,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Error {}
