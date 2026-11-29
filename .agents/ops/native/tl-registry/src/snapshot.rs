use crate::error::{Error, Result};
use crate::files::{Files, INDEX, PinnedFile, Reads, same_fingerprint, same_stamp};
use caseless::default_case_fold_str as casefold;
use serde::Serialize;
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::rc::Rc;

#[derive(Clone, PartialEq, Serialize)]
pub(crate) struct Owner {
    session: String,
    status: String,
    generation: Number,
}

impl Owner {
    pub fn read(value: &Value, index: bool) -> Result<Self> {
        let invalid =
            || Error::format("invalid ownership index entry or parent-session data types");
        let fields = value.as_object().ok_or_else(invalid)?;
        if index && fields.len() != 3 {
            return Err(invalid());
        }
        let session = fields
            .get("session")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(invalid)?;
        let status = fields
            .get("status")
            .and_then(Value::as_str)
            .filter(|s| matches!(*s, "active" | "released" | "ended" | "handoff_pending"))
            .ok_or_else(invalid)?;
        let generation = fields
            .get("generation")
            .and_then(Value::as_number)
            .filter(|n| n.as_str().bytes().all(|digit| digit.is_ascii_digit()) && n.as_str() != "0")
            .ok_or_else(invalid)?;
        Ok(Self {
            session: session.to_owned(),
            status: status.to_owned(),
            generation: generation.clone(),
        })
    }
}

pub(crate) fn unique_sessions<'a>(owners: impl IntoIterator<Item = &'a Owner>) -> bool {
    let mut active = HashSet::new();
    owners.into_iter().all(|owner| {
        !matches!(owner.status.as_str(), "active" | "handoff_pending")
            || active.insert(owner.session.as_str())
    })
}

pub(crate) fn record_path(key: &str) -> String {
    let encoded = serde_json::to_vec(key).expect("string serializes as JSON");
    format!("parents/{:x}.json", Sha256::digest(encoded))
}

pub(crate) fn record_owner(value: &Value) -> Result<Owner> {
    let owner = Owner::read(value, false)?;
    if !value["tasks"]
        .as_object()
        .is_some_and(|tasks| tasks.values().all(Value::is_object))
        || !value["reviews"].is_array()
        || value.get("assignment_origin").is_some_and(|origin| {
            !matches!(origin.as_str(), Some("register" | "handoff" | "dispatcher"))
        })
    {
        return Err(Error::format("invalid parent-session record"));
    }
    Ok(owner)
}

#[derive(Clone)]
pub(crate) struct Record {
    pub disk_key: String,
    pub owner: Owner,
    path: String,
    file: Option<PinnedFile>,
    value: OnceCell<Rc<Value>>,
}

impl Record {
    pub fn read(&self, reads: &mut Reads) -> Result<&Value> {
        if self.value.get().is_none() {
            let file = self
                .file
                .as_ref()
                .expect("unmaterialized record owns a file");
            let value = file.json(&self.path, reads)?;
            let ownership = serde_json::to_value(&self.owner).expect("owner serializes as JSON");
            if ["session", "status", "generation"]
                .iter()
                .any(|key| value[key] != ownership[key])
            {
                return Err(Error::registry(
                    "registry_mismatch",
                    INDEX,
                    "parent ownership index disagrees with its record; restore the saved migration/transaction backup",
                ));
            }
            record_owner(&value)?;
            let _ = self.value.set(Rc::new(value));
        }
        Ok(self.value.get().expect("record was materialized"))
    }

    fn differs(&self, other: &Self, reads: &mut Reads) -> Result<bool> {
        if let (Some(before), Some(after)) = (&self.file, &other.file) {
            if self.owner == other.owner && same_fingerprint(&before.stamp, &after.stamp) {
                return Ok(false);
            }
            // An editor can write the original inode in place. There is no
            // previous file to compare unless read before the edit.
            if before.same_inode(after) {
                other.read(reads)?;
                return Ok(true);
            }
        }
        Ok(self.read(reads)? != other.read(reads)?)
    }
}

pub(crate) struct Snapshot {
    pub version: u8,
    index_file: Option<PinnedFile>,
    pub split_index: Option<Value>,
    pub rows: BTreeMap<String, Record>,
}

#[derive(Serialize)]
pub(crate) struct View<'a> {
    version: u8,
    exists: bool,
    owners: BTreeMap<&'a str, &'a Owner>,
}

impl Snapshot {
    pub fn read(files: &mut Files, previous: Option<&Self>, reads: &mut Reads) -> Result<Self> {
        files.verify()?;
        let stamp = files.stat(INDEX)?;
        let unchanged = previous.filter(|s| same_stamp(s.stamp(), stamp));
        if let Some(snapshot) = unchanged.filter(|snapshot| snapshot.version == 1) {
            return Ok(Self {
                version: 1,
                index_file: snapshot.index_file.clone(),
                split_index: None,
                rows: snapshot.rows.clone(),
            });
        }
        let index_file = match unchanged {
            Some(snapshot) => snapshot.index_file.clone(),
            None => files.pin(INDEX)?,
        };
        let Some(file) = &index_file else {
            return Ok(Self {
                version: 1,
                index_file,
                split_index: None,
                rows: BTreeMap::new(),
            });
        };
        let mut index = match unchanged.and_then(|s| s.split_index.as_ref()) {
            Some(index) => index.clone(),
            None => file.json(INDEX, reads)?,
        };
        let invalid = || Error::format("unknown or malformed parent-session state");
        let envelope = index.as_object_mut().ok_or_else(invalid)?;
        let version = match envelope.get("version").and_then(Value::as_u64) {
            Some(1) if envelope.len() == 2 => 1,
            Some(2) if envelope.len() == 2 => 2,
            _ => return Err(invalid()),
        };
        let mut inline;
        let entries = if version == 1 {
            inline = envelope.remove("parents").ok_or_else(invalid)?;
            inline
                .as_object_mut()
                .map(std::mem::take)
                .ok_or_else(invalid)?
        } else {
            let entries = envelope
                .get("parents")
                .and_then(Value::as_object)
                .ok_or_else(invalid)?;
            if !entries.is_empty() {
                files.ensure_parents(false)?;
            }
            entries.clone()
        };
        let mut rows = BTreeMap::new();
        for (disk_key, value) in entries {
            let key = casefold(&disk_key);
            if rows.contains_key(&key) {
                return Err(Error::format(format!(
                    "registry contains a repository alias collision: {key}"
                )));
            }
            let row = if version == 1 {
                Record {
                    disk_key,
                    owner: record_owner(&value)?,
                    path: INDEX.to_owned(),
                    file: None,
                    value: OnceCell::from(Rc::new(value)),
                }
            } else {
                let owner = Owner::read(&value, true)?;
                let old = previous
                    .and_then(|s| s.rows.get(&key))
                    .filter(|row| row.disk_key == disk_key);
                let path = old
                    .filter(|_| previous.is_some_and(|s| s.version == 2))
                    .map_or_else(|| record_path(&disk_key), |row| row.path.clone());
                let stamp = files.stat(&path)?;
                if let Some(old) = old.filter(|old| {
                    old.owner == owner
                        && old
                            .file
                            .as_ref()
                            .is_some_and(|file| same_stamp(Some(file.stamp), stamp))
                }) {
                    old.clone()
                } else {
                    let file = files.pin(&path)?.ok_or_else(|| {
                        Error::registry(
                            "registry_record_missing",
                            &path,
                            "a parent record listed in the registry is missing",
                        )
                    })?;
                    Record {
                        disk_key,
                        owner,
                        path,
                        file: Some(file),
                        value: OnceCell::new(),
                    }
                }
            };
            rows.insert(key, row);
        }
        if !unique_sessions(rows.values().map(|row| &row.owner)) {
            return Err(Error::format(
                "registry contains multiple active parents for one session",
            ));
        }
        Ok(Self {
            version,
            index_file,
            split_index: (version == 2).then_some(index),
            rows,
        })
    }

    fn stamp(&self) -> Option<rustix::fs::Stat> {
        self.index_file.as_ref().map(|file| file.stamp)
    }

    pub fn matches(&self, files: &Files) -> Result<bool> {
        files.verify()?;
        if !same_stamp(self.stamp(), files.stat(INDEX)?) {
            return Ok(false);
        }
        if self.version == 2 {
            for row in self.rows.values() {
                if !same_stamp(
                    row.file.as_ref().map(|file| file.stamp),
                    files.stat(&row.path)?,
                ) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub fn view(&self) -> View<'_> {
        View {
            version: self.version,
            exists: self.index_file.is_some(),
            owners: self
                .rows
                .iter()
                .map(|(key, row)| (key.as_str(), &row.owner))
                .collect(),
        }
    }

    pub fn read_row(&self, key: &str, reads: &mut Reads) -> Result<Option<&Value>> {
        self.rows.get(key).map(|row| row.read(reads)).transpose()
    }

    pub fn changed(&self, after: &Self, reads: &mut Reads) -> Result<BTreeSet<String>> {
        let mut changed = BTreeSet::new();
        for (key, before) in &self.rows {
            if let Some(next) = after.rows.get(key)
                && !before.differs(next, reads)?
            {
                continue;
            }
            changed.insert(key.clone());
        }
        for (key, row) in &after.rows {
            if !self.rows.contains_key(key) {
                row.read(reads)?;
                changed.insert(key.clone());
            }
        }
        Ok(changed)
    }
}

/// Return the fields used by worker path and branch checks. The Python caller
/// still owns the worker enumeration, path resolution and redaction rules.
pub(crate) fn project_tasks(value: &Value) -> Value {
    fn project(task: &Value, include_helpers: bool) -> Value {
        let Some(task) = task.as_object() else {
            return task.clone();
        };
        let mut output = Map::new();
        for field in ["branch", "worktree", "worker_runs", "launch_failures"] {
            if let Some(value) = task.get(field) {
                let field_value = match (field, value.as_array()) {
                    ("worker_runs", Some(entries)) => select(entries, "run_dir"),
                    ("launch_failures", Some(entries)) => select(entries, "stderr_file"),
                    _ => value.clone(),
                };
                output.insert(field.to_owned(), field_value);
            }
        }
        if include_helpers && let Some(helpers) = task.get("helpers") {
            let value = if let Some(helpers) = helpers.as_object() {
                Value::Object(
                    helpers
                        .iter()
                        .map(|(key, task)| (key.clone(), project(task, false)))
                        .collect(),
                )
            } else {
                helpers.clone()
            };
            output.insert("helpers".to_owned(), value);
        }
        Value::Object(output)
    }

    fn select(entries: &[Value], field: &str) -> Value {
        Value::Array(
            entries
                .iter()
                .map(|entry| {
                    if let Some(object) = entry.as_object() {
                        Value::Object(
                            object
                                .get(field)
                                .map(|v| (field.to_owned(), v.clone()))
                                .into_iter()
                                .collect(),
                        )
                    } else {
                        entry.clone()
                    }
                })
                .collect(),
        )
    }

    Value::Object(
        value["tasks"]
            .as_object()
            .expect("validated tasks")
            .iter()
            .map(|(key, task)| (key.clone(), project(task, true)))
            .collect(),
    )
}

pub(crate) fn project_reviews(value: &Value) -> Value {
    let mut projection = Map::new();
    if let Some(merges) = value.get("knowledge_merges") {
        projection.insert("knowledge_merges".to_owned(), merges.clone());
    }
    let reviews = value["reviews"].as_array().expect("validated reviews");
    let requests = reviews
        .iter()
        .filter_map(|review| {
            let request = review.get("request")?;
            (request["schema_version"].as_u64() == Some(4)).then(|| {
                let fields = ["schema_version", "review_run_id", "prs", "kind"];
                let reference: Map<_, _> = fields
                    .into_iter()
                    .filter_map(|key| {
                        request
                            .get(key)
                            .map(|value| (key.to_owned(), value.clone()))
                    })
                    .collect();
                serde_json::json!({"request": reference})
            })
        })
        .collect();
    projection.insert("reviews".to_owned(), Value::Array(requests));
    Value::Object(projection)
}
