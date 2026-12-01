use serde::Serialize;

pub(crate) type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Serialize)]
pub(crate) struct Error {
    reason: &'static str,
    path: String,
    detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    errno: Option<i32>,
}

impl Error {
    pub fn registry(
        reason: &'static str,
        path: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            reason,
            path: path.into(),
            detail: detail.into(),
            entry: None,
            location: None,
            errno: None,
        }
    }

    pub fn file(
        reason: &'static str,
        path: &str,
        entry: &'static str,
        location: impl Into<String>,
        errno: Option<i32>,
    ) -> Self {
        Self {
            entry: Some(entry),
            location: Some(location.into()),
            errno,
            ..Self::registry(reason, path, reason)
        }
    }

    pub fn conflict(detail: &'static str) -> Self {
        Self::registry("registry_conflict", "registry.json", detail)
    }

    pub fn format(detail: impl Into<String>) -> Self {
        Self::registry("registry_format", "registry.json", detail)
    }

    pub fn protocol(detail: &'static str) -> Self {
        Self::registry("registry_native_protocol", "registry.json", detail)
    }
}
