use crate::files::{ENTRIES, Layout, MANIFEST, read_json, set_link};
use crate::process::python_search_paths;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const SCHEMA: u32 = 1;
pub const LAUNCH_PROTOCOL: u32 = 1;
/// The generation preparation this Supervisor performs. Level 1 ships the
/// level-0 bytecode in the frozen tree. A manifest without the field was
/// prepared before that (level 0), and the same source is prepared again.
pub const PREPARATION: u32 = 1;

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    pub schema_version: u32,
    pub repo_root: PathBuf,
    pub remote: String,
    pub branch: String,
    pub python: PathBuf,
    pub cargo: PathBuf,
}

impl Config {
    pub fn read(layout: &Layout) -> Result<Self> {
        let config: Self = read_json(&layout.config())?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.schema_version == SCHEMA, "unsupported config schema");
        for path in [&self.repo_root, &self.python, &self.cargo] {
            ensure!(path.is_absolute(), "{} must be absolute", path.display());
            ensure!(
                !path.as_os_str().as_encoded_bytes().contains(&0),
                "NUL in config path"
            );
        }
        ensure!(valid_name(&self.remote), "invalid remote name");
        ensure!(
            !self.branch.is_empty()
                && !self.branch.starts_with('-')
                && !self
                    .branch
                    .bytes()
                    .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace()),
            "invalid branch name"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub id: String,
    pub seq: u64,
    pub source_sha: String,
    pub tree_ids: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_sha256: Option<String>,
    pub launch_protocol: u32,
    #[serde(default)]
    pub preparation: u32,
    pub created_at: u64,
    pub verification: Verification,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub native: BTreeMap<String, NativeArtifact>,
}

impl Manifest {
    pub fn read(root: &Path, id: &str) -> Result<Self> {
        let path = root.join(MANIFEST);
        ensure!(
            fs::symlink_metadata(&path)?.is_file(),
            "{} is not a regular manifest",
            path.display()
        );
        let manifest: Self = read_json(&path)?;
        ensure!(
            manifest.schema_version == SCHEMA,
            "unsupported manifest schema"
        );
        ensure!(
            manifest.id == id && generation_seq(id) == Some(manifest.seq),
            "incorrect generation identity"
        );
        ensure!(
            git_id(&manifest.source_sha) && id.ends_with(&manifest.source_sha[..12]),
            "incorrect source_sha"
        );
        ensure!(
            !manifest.tree_ids.is_empty() && manifest.tree_ids.values().all(|oid| git_id(oid)),
            "invalid tree_ids"
        );
        ensure!(
            manifest
                .spec_sha256
                .as_deref()
                .is_none_or(|sha| sha.len() == 64 && lower_hex(sha)),
            "invalid spec_sha256"
        );
        Ok(manifest)
    }

    pub fn require_passed(&self) -> Result<()> {
        ensure!(
            self.launch_protocol == LAUNCH_PROTOCOL,
            "unsupported launch protocol {}",
            self.launch_protocol
        );
        ensure!(
            self.verification.status == VerificationStatus::Passed,
            "generation has not passed verification"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NativeArtifact {
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Verification {
    pub status: VerificationStatus,
    pub checks: Value,
    pub at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    Pending,
    Passed,
    Held,
    Rejected,
}

pub fn generation_seq(id: &str) -> Option<u64> {
    let (sequence, sha) = id.split_once('-')?;
    if sequence.len() != 6
        || !sequence.bytes().all(|c| c.is_ascii_digit())
        || sha.len() != 12
        || !lower_hex(sha)
    {
        return None;
    }
    sequence.parse().ok().filter(|&seq| seq > 0)
}

pub fn git_id(id: &str) -> bool {
    matches!(id.len(), 40 | 64) && lower_hex(id)
}

fn lower_hex(value: &str) -> bool {
    value
        .bytes()
        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub fn valid_name(value: &str) -> bool {
    value
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
}

pub fn read_pointer(layout: &Layout, name: &str) -> Result<Option<String>> {
    let path = layout.home.join(name);
    let target = match fs::read_link(&path) {
        Ok(target) => target,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("readlink {}", path.display())),
    };
    let id = target
        .to_str()
        .and_then(|target| target.strip_prefix("generations/"))
        .filter(|id| generation_seq(id).is_some())
        .with_context(|| format!("{} must point to generations/<id>", path.display()))?;
    Ok(Some(id.to_owned()))
}

pub fn switch_pointer(layout: &Layout, name: &str, id: &str) -> Result<()> {
    ensure!(generation_seq(id).is_some(), "invalid generation id {id}");
    set_link(&layout.home.join(name), &Path::new("generations").join(id))
}

#[derive(Deserialize)]
pub struct EntryTable {
    schema_version: u32,
    #[serde(default)]
    pub board_migration_protocol: Option<u32>,
    entries: BTreeMap<String, Entry>,
}

#[derive(Deserialize)]
struct Entry {
    module: String,
}

impl EntryTable {
    pub fn read(root: &Path) -> Result<Self> {
        let table: Self = read_json(&root.join(ENTRIES))?;
        ensure!(table.schema_version == SCHEMA, "unsupported entries schema");
        ensure!(!table.entries.is_empty(), "entries table is empty");
        for (name, entry) in &table.entries {
            ensure!(
                entry_name(name) && python_module(&entry.module),
                "invalid entry {name:?}"
            );
        }
        Ok(table)
    }

    pub fn module(&self, entry: &str) -> Result<&str> {
        self.entries
            .get(entry)
            .map(|entry| entry.module.as_str())
            .with_context(|| format!("entry {entry:?} is missing"))
    }
}

fn entry_name(name: &str) -> bool {
    name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && name
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

fn python_module(name: &str) -> bool {
    name.split('.').all(|part| {
        let mut bytes = part.bytes();
        bytes
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
            && bytes.all(|c| c.is_ascii_alphanumeric() || c == b'_')
    })
}

pub fn require_python_module(root: &Path, module: &str) -> Result<()> {
    ensure!(python_module(module), "invalid Python module {module:?}");
    let root = root.canonicalize()?;
    let mut parents = Vec::from(python_search_paths(&root));
    let mut parts = module.split('.').peekable();
    while let Some(part) = parts.next() {
        let mut children = Vec::new();
        for directory in parents {
            let stem = directory.join(part);
            // A regular package or module wins over namespace portions gathered
            // so far. Resolve dotted names using that package's directory.
            if is_tree_source(&root, &stem.join("__init__.py"))? {
                children = vec![stem];
                break;
            }
            if is_tree_source(&root, &stem.with_extension("py"))? {
                ensure!(
                    parts.peek().is_none(),
                    "module {module:?} has a non-package parent"
                );
                return Ok(());
            }
            children.push(stem);
        }
        parents = children;
    }
    for package in parents {
        if is_tree_source(&root, &package.join("__main__.py"))? {
            return Ok(());
        }
    }
    bail!(
        "module {module:?} has no runnable source in {}",
        root.display()
    )
}

fn is_tree_source(root: &Path, source: &Path) -> Result<bool> {
    match fs::metadata(source) {
        Ok(metadata) if metadata.is_file() => {
            ensure!(
                source.canonicalize()?.starts_with(root),
                "module source escapes {}: {}",
                root.display(),
                source.display()
            );
            Ok(true)
        }
        Ok(_) => Ok(false),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => {
            Err(error).with_context(|| format!("inspect module source {}", source.display()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_id_validates_sequence_and_sha_prefix() {
        assert_eq!(generation_seq("000013-01deadbeef24"), Some(13));
        for invalid in [
            "000000-01deadbeef24",
            "+00013-01deadbeef24",
            "000013-01DEADBEEF24",
            "000013-01deadbeef24/x",
            "0000013-01deadbeef24",
            "../000013-01deadbeef24",
        ] {
            assert_eq!(generation_seq(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn modules_are_dotted_identifiers() {
        assert!(python_module("runtime._verify2"));
        for invalid in ["", "-c", "main..sub", "main/foo", "1test", "main:run"] {
            assert!(!python_module(invalid), "{invalid}");
        }
    }
}
