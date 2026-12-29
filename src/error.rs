//! Error and result types for `hep-hist`.

/// Errors returned when reading, writing, validating, or converting a histogram.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Input violates the UHI schema, or a histogram has inconsistent components.
    ///
    /// `at` identifies the location (e.g., `axes[1].edges` or `storage.values`, prefixed by the histogram name or zip
    /// entry when applicable) and `reason` explains the violation.
    #[error("{at}{}{reason}", if at.is_empty() { "" } else if at.ends_with(':') { " " } else { ": " })]
    Invalid { at: String, reason: String },
    /// Valid input or histogram feature that this crate does not support.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Invalid JSON syntax (location reported by `serde_json`).
    #[error("JSON syntax: {0}")]
    Json(#[from] serde_json::Error),
    /// Error returned by the `zip` crate while reading or writing a zip archive.
    #[error("zip: {0}")]
    Zip(#[from] ::zip::result::ZipError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// Error returned by `hep-root` while reading a ROOT file (requires the `root` feature).
    #[cfg(feature = "root")]
    #[error("ROOT: {0}")]
    Root(#[from] hep_root::Error),
    /// Error returned by `hep-root` while writing a ROOT object or file (requires the `root` feature).
    #[cfg(feature = "root")]
    #[error("ROOT writer: {0}")]
    RootWrite(#[from] hep_root::write::WriteError),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// Prepends `prefix` to the location path of an `Error::Invalid`.
    pub(crate) fn within(self, prefix: &str) -> Error {
        match self {
            Error::Invalid { at, reason } => invalid(join(prefix, &at), reason),
            other => other,
        }
    }
}

pub(crate) fn invalid(at: impl Into<String>, reason: impl Into<String>) -> Error {
    Error::Invalid {
        at: at.into(),
        reason: reason.into(),
    }
}

/// Joins `at` and `key` into a dotted field path (e.g., `axes[0]` and `edges` -> `axes[0].edges`), omitting the dot
/// when `at` ends with `:` (such as a zip entry prefix `h.json:`).
pub(crate) fn join(at: &str, key: &str) -> String {
    if at.is_empty() || at.ends_with(':') || key.is_empty() {
        format!("{at}{key}")
    } else {
        format!("{at}.{key}")
    }
}
