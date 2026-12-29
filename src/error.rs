//! The one error type of the crate.

/// What went wrong reading, writing, checking or converting a histogram.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Input that does not follow the UHI schema, or a histogram whose parts do not fit together: `at` is where
    /// (`axes[1].edges`, `storage.values`, preceded by the histogram's name or zip entry when there is one) and
    /// `reason` why.
    #[error("{at}{}{reason}", if at.is_empty() { "" } else if at.ends_with(':') { " " } else { ": " })]
    Invalid { at: String, reason: String },
    /// Something valid that this crate does not read, write or convert, named.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// Text that is not JSON (`serde_json` says where).
    #[error("JSON syntax: {0}")]
    Json(#[from] serde_json::Error),
    /// A zip archive that the `zip` crate cannot read or write.
    #[error("zip: {0}")]
    Zip(#[from] ::zip::result::ZipError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// hep-root's reader failed (feature `root`).
    #[cfg(feature = "root")]
    #[error("ROOT: {0}")]
    Root(#[from] hep_root::Error),
    /// hep-root's writer refused an object or a file (feature `root`).
    #[cfg(feature = "root")]
    #[error("ROOT writer: {0}")]
    RootWrite(#[from] hep_root::write::WriteError),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// This error with `prefix` before its place: what a part reports of itself, in the whole.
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

/// `at` and `key` joined as a path: `axes[0]` and `edges` give `axes[0].edges`; after a zip entry's `h.json:`,
/// no dot.
pub(crate) fn join(at: &str, key: &str) -> String {
    if at.is_empty() || at.ends_with(':') || key.is_empty() {
        format!("{at}{key}")
    } else {
        format!("{at}.{key}")
    }
}
