use crate::contract::{Manifest, SCHEMA, VerificationStatus, generation_seq, git_id};
use crate::files::{Layout, exists, read_json, write_json};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const ACTIVE: &str = "active";
pub const PARKED: &str = "active.disabled";
pub const PIN: &str = "pin";
pub const INDEX: &str = "index.json";
pub const DISABLED_INDEX: &str = "index.disabled.json";
pub const STATUS: &str = "status.json";

pub fn disabled(layout: &Layout) -> Result<bool> {
    Ok(exists(&layout.home.join(PARKED))? || exists(&layout.home.join(DISABLED_INDEX))?)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationState {
    Building,
    Verified,
    Active,
    Retired,
    Held,
    Rejected,
    Removed,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct GenerationRecord {
    pub source_sha: String,
    pub state: GenerationState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl GenerationRecord {
    pub fn for_manifest(manifest: &Manifest) -> Self {
        let verification = &manifest.verification;
        Self {
            source_sha: manifest.source_sha.clone(),
            state: match verification.status {
                VerificationStatus::Pending => GenerationState::Building,
                VerificationStatus::Passed => GenerationState::Verified,
                VerificationStatus::Held => GenerationState::Held,
                VerificationStatus::Rejected => GenerationState::Rejected,
            },
            checked_at: (verification.status != VerificationStatus::Pending)
                .then_some(verification.at),
            reason: verification.reason.clone(),
            detail: verification.detail.clone(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Index {
    pub schema_version: u32,
    pub next_seq: u64,
    pub generations: BTreeMap<String, GenerationRecord>,
}

impl Default for Index {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA,
            next_seq: 1,
            generations: BTreeMap::new(),
        }
    }
}

impl Index {
    pub fn read(path: &Path) -> Result<Self> {
        let index: Self = read_json(path).context("index unavailable; run tl-runtime repair")?;
        ensure!(
            index.schema_version == SCHEMA && index.next_seq > 0,
            "invalid index; run tl-runtime repair"
        );
        for (id, record) in &index.generations {
            ensure!(
                generation_seq(id).is_some_and(|seq| seq < index.next_seq)
                    && git_id(&record.source_sha)
                    && id.ends_with(&record.source_sha[..12]),
                "invalid index record {id}; run tl-runtime repair"
            );
        }
        Ok(index)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        write_json(path, self)
    }

    pub fn allocate(&mut self, sha: &str) -> Result<String> {
        let short = sha
            .get(..12)
            .filter(|_| git_id(sha))
            .context("invalid candidate SHA")?;
        ensure!(self.next_seq <= 999_999, "generation sequence exhausted");
        let id = format!("{:06}-{short}", self.next_seq);
        self.next_seq += 1;
        Ok(id)
    }

    pub fn insert(&mut self, manifest: &Manifest) {
        self.next_seq = self.next_seq.max(manifest.seq + 1);
        self.generations.insert(
            manifest.id.clone(),
            GenerationRecord::for_manifest(manifest),
        );
    }

    pub fn reconcile_active(&mut self, active: Option<&Manifest>) {
        if let Some(manifest) = active {
            self.insert(manifest);
        }
        for (id, record) in &mut self.generations {
            if active.is_some_and(|manifest| &manifest.id == id) {
                record.state = GenerationState::Active;
            } else if record.state == GenerationState::Active {
                record.state = GenerationState::Retired;
            }
        }
    }
}

pub fn generation_dirs(layout: &Layout) -> Result<Vec<(String, PathBuf)>> {
    let mut directories = Vec::new();
    for entry in fs::read_dir(layout.generations())? {
        let entry = entry?;
        if let Ok(name) = entry.file_name().into_string()
            && generation_seq(&name).is_some()
        {
            ensure!(
                entry.file_type()?.is_dir(),
                "{} is not a generation directory",
                entry.path().display()
            );
            directories.push((name, entry.path()));
        }
    }
    directories.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(directories)
}
