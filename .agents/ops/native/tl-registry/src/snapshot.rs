use crate::error::{Error, Result};
use crate::files::{Files, INDEX, JOURNAL, PinnedFile, Reads, same_fingerprint, same_stamp};
use crate::transaction::ownership_rows;
use caseless::default_case_fold_str as casefold;
use serde::Serialize;
use serde_json::{Map, Number, Value};
use sha2::{Digest, Sha256};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

#[derive(Clone, PartialEq, Serialize)]
pub(crate) struct Owner {
    session: String,
    status: String,
    generation: Number,
}

impl Owner {
    fn fields(value: &Value) -> Option<Self> {
        let fields = value.as_object()?;
        let session = fields.get("session")?.as_str()?;
        let status = fields.get("status")?.as_str()?;
        let generation = fields.get("generation")?.as_number().filter(|n| {
            n.as_str()
                .trim_start_matches('-')
                .bytes()
                .all(|digit| digit.is_ascii_digit())
        })?;
        Some(Self {
            session: session.to_owned(),
            status: status.to_owned(),
            generation: generation.clone(),
        })
    }

    pub fn indexed(value: &Value) -> Result<Self> {
        Self::fields(value)
            .filter(|_| value.as_object().is_some_and(|fields| fields.len() == 3))
            .ok_or_else(|| Error::format("invalid ownership index entry"))
    }

    pub fn from_record(key: &str, value: &Value) -> Result<Self> {
        Self::fields(value)
            .ok_or_else(|| Error::format(format!("invalid parent-session data types: {key}")))?
            .validate(key)
    }

    fn validate(self, key: &str) -> Result<Self> {
        if !known_status(&self.status) {
            return Err(Error::format(format!(
                "invalid parent-session record: {key}"
            )));
        }
        if self.session.is_empty()
            || self.generation.as_str().starts_with('-')
            || self.generation.as_str() == "0"
        {
            return Err(Error::format(format!(
                "invalid parent-session data types: {key}"
            )));
        }
        Ok(self)
    }
}

fn known_status(status: &str) -> bool {
    matches!(status, "active" | "released" | "ended" | "handoff_pending")
}

pub(crate) fn manual_owner(value: &Value) -> bool {
    if value["owner_mode"].as_str() != Some("manual") {
        return false;
    }
    Owner::indexed(&value["assignment_binding"])
        .is_ok_and(|binding| Owner::fields(value).as_ref() == Some(&binding))
}

pub(crate) fn valid_session_owners<'a>(
    owners: impl IntoIterator<Item = (&'a str, &'a Owner)>,
    mut is_manual: impl FnMut(&str) -> Result<bool>,
) -> Result<bool> {
    let mut active = HashMap::new();
    for (key, owner) in owners {
        if !matches!(owner.status.as_str(), "active" | "handoff_pending") {
            continue;
        }
        if let Some(first) = active.insert(owner.session.as_str(), key)
            && !(is_manual(first)? && is_manual(key)?)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod ownership_tests {
    use super::*;
    use serde_json::json;

    fn bound_mode(owner: &Owner, mode: &str) -> Value {
        let mut row = serde_json::to_value(owner).unwrap();
        row["assignment_binding"] = row.clone();
        row["owner_mode"] = json!(mode);
        row
    }

    #[test]
    fn multiple_manual_assignments_only_read_colliding_records() {
        let active = Owner::indexed(&json!({
            "session": "one", "status": "active", "generation": 1,
        }))
        .unwrap();
        let pending = Owner::indexed(&json!({
            "session": "one", "status": "handoff_pending", "generation": 2,
        }))
        .unwrap();
        let unrelated = Owner::indexed(&json!({
            "session": "another", "status": "active", "generation": 1,
        }))
        .unwrap();
        let allowed = valid_session_owners(
            [
                ("first", &active),
                ("peer", &unrelated),
                ("second", &pending),
            ],
            |key| match key {
                "first" => Ok(manual_owner(&bound_mode(&active, "manual"))),
                "second" => Ok(manual_owner(&bound_mode(&pending, "manual"))),
                _ => panic!("unrelated record must not be read"),
            },
        );
        assert!(allowed.unwrap());
    }

    #[test]
    fn autonomous_or_unclassified_assignment_prevents_multiple_owners() {
        let active = Owner::indexed(&json!({
            "session": "one", "status": "active", "generation": 1,
        }))
        .unwrap();
        for other in [
            bound_mode(&active, "autonomous"),
            json!({"owner_mode": "manual"}),
            json!({}),
        ] {
            let manual = bound_mode(&active, "manual");
            for records in [[&manual, &other], [&other, &manual]] {
                let allowed = valid_session_owners([("a", &active), ("b", &active)], |key| {
                    Ok(manual_owner(records[usize::from(key == "b")]))
                });
                assert!(!allowed.unwrap());
            }
        }
    }

    #[test]
    fn old_owner_fields_cannot_supply_a_manual_mode() {
        let owner = Owner::indexed(&json!({
            "session": "one", "status": "active", "generation": 1,
        }))
        .unwrap();
        for (field, changed) in [
            ("session", json!("other")),
            ("status", json!("handoff_pending")),
            ("generation", json!(2)),
        ] {
            let mut record = bound_mode(&owner, "manual");
            record[field] = changed;
            assert!(!manual_owner(&record));
        }
    }
}

pub(crate) fn record_path(key: &str) -> String {
    let encoded = serde_json::to_vec(key).expect("string serializes as JSON");
    format!("parents/{:x}.json", Sha256::digest(encoded))
}

pub(crate) fn record_owner(key: &str, value: &Value) -> Result<Owner> {
    if ["session", "status", "generation", "tasks", "reviews"]
        .iter()
        .any(|field| value.get(field).is_none())
        || !value["status"].as_str().is_some_and(known_status)
    {
        return Err(Error::format(format!(
            "invalid parent-session record: {key}"
        )));
    }
    let invalid = || Error::format(format!("invalid parent-session data types: {key}"));
    let owner = Owner::from_record(key, value)?;
    if !value["tasks"]
        .as_object()
        .is_some_and(|tasks| tasks.values().all(Value::is_object))
        || !value["reviews"].is_array()
        || value.get("assignment_origin").is_some_and(|origin| {
            !matches!(origin.as_str(), Some("register" | "handoff" | "dispatcher"))
        })
        || value
            .get("owner_mode")
            .is_some_and(|mode| !matches!(mode.as_str(), Some("manual" | "autonomous")))
    {
        return Err(invalid());
    }
    Ok(owner)
}

#[derive(Clone)]
pub(crate) struct Record {
    pub disk_key: String,
    owner: Option<Owner>,
    validated: bool,
    path: String,
    file: Option<PinnedFile>,
    value: OnceCell<Rc<Value>>,
}

impl Record {
    pub fn owner(&self) -> &Owner {
        self.owner
            .as_ref()
            .expect("validated parent has ownership fields")
    }

    fn check_split_value(&self, value: &Value) -> Result<()> {
        if Owner::fields(value).as_ref() != self.owner.as_ref() {
            return Err(Error::registry(
                "registry_mismatch",
                INDEX,
                "parent ownership index disagrees with its record; restore the saved migration/transaction backup",
            ));
        }
        if self.validated {
            record_owner(&self.disk_key, value)?;
        }
        Ok(())
    }

    pub fn read(&self, reads: &mut Reads) -> Result<&Value> {
        if self.value.get().is_none() {
            let file = self
                .file
                .as_ref()
                .expect("unmaterialized record owns a file");
            let value = file.json(&self.path, reads)?;
            self.check_split_value(&value)?;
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
    pub validated: bool,
    index_file: Option<PinnedFile>,
    pub split_index: Option<Value>,
    pub rows: BTreeMap<String, Record>,
}

#[derive(Serialize)]
pub(crate) struct View<'a> {
    version: u8,
    exists: bool,
    owners: BTreeMap<&'a str, &'a Owner>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keys: Option<Vec<&'a str>>,
}

impl Snapshot {
    pub fn read(
        files: &mut Files,
        previous: Option<&Self>,
        validated: bool,
        reads: &mut Reads,
    ) -> Result<Self> {
        if files.writable() {
            return Self::capture(files, previous, validated, reads);
        }
        // Lock-free readers can straddle index publication. Retry with the
        // matching journal and index instead of pairing two transactions.
        for _ in 0..3 {
            let index = files.stat(INDEX)?;
            let journal = files.stat(JOURNAL)?;
            let snapshot = Self::capture(files, previous, validated, reads);
            if same_stamp(index, files.stat(INDEX)?) && same_stamp(journal, files.stat(JOURNAL)?) {
                return snapshot;
            }
        }
        Err(Error::conflict(
            "parent registry changed while opening a read-only view",
        ))
    }

    fn capture(
        files: &mut Files,
        previous: Option<&Self>,
        validated: bool,
        reads: &mut Reads,
    ) -> Result<Self> {
        files.verify()?;
        let stamp = files.stat(INDEX)?;
        let unchanged = previous.filter(|s| same_stamp(s.stamp(), stamp));
        if let Some(snapshot) = unchanged.filter(|snapshot| snapshot.version == 1) {
            return Ok(Self {
                version: 1,
                validated,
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
                validated,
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
        let mut recovered = if version == 2 && !files.writable() {
            ownership_rows(files, &index, reads)?
        } else {
            BTreeMap::new()
        };
        let mut rows = BTreeMap::new();
        for (disk_key, value) in entries {
            let key = if validated {
                casefold(&disk_key)
            } else {
                disk_key.clone()
            };
            if rows.contains_key(&key) {
                return Err(Error::format(format!(
                    "registry contains a repository alias collision: {key}"
                )));
            }
            let row = if version == 1 {
                let owner = if validated {
                    Some(record_owner(&disk_key, &value)?)
                } else {
                    None
                };
                Record {
                    disk_key,
                    owner,
                    validated,
                    path: INDEX.to_owned(),
                    file: None,
                    value: OnceCell::from(Rc::new(value)),
                }
            } else {
                let owner = Owner::indexed(&value)?;
                let owner = Some(if validated {
                    owner.validate(&disk_key)?
                } else {
                    owner
                });
                let old = previous
                    .and_then(|s| s.rows.get(&key))
                    .filter(|row| row.disk_key == disk_key);
                let path = old
                    .filter(|_| previous.is_some_and(|s| s.version == 2))
                    .map_or_else(|| record_path(&disk_key), |row| row.path.clone());
                if let Some(value) = recovered.remove(&path) {
                    let row = Record {
                        disk_key,
                        owner,
                        validated,
                        path,
                        file: None,
                        value: OnceCell::from(Rc::new(value)),
                    };
                    row.check_split_value(
                        row.value.get().expect("journal record was materialized"),
                    )?;
                    rows.insert(key, row);
                    continue;
                }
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
                        validated,
                        path,
                        file: Some(file),
                        value: OnceCell::new(),
                    }
                }
            };
            rows.insert(key, row);
        }
        if validated
            && !valid_session_owners(
                rows.iter().map(|(key, row)| (key.as_str(), row.owner())),
                |key| Ok(manual_owner(rows[key].read(reads)?)),
            )?
        {
            return Err(Error::format(
                "registry contains multiple active parents for one session",
            ));
        }
        Ok(Self {
            version,
            validated,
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
                .filter(|_| self.validated)
                .map(|(key, row)| (key.as_str(), row.owner()))
                .collect(),
            keys: (!self.validated).then(|| self.rows.keys().map(String::as_str).collect()),
        }
    }

    pub fn read_row(&self, key: &str, reads: &mut Reads) -> Result<Option<&Value>> {
        self.rows.get(key).map(|row| row.read(reads)).transpose()
    }

    pub fn read_folded_row(&self, key: &str, reads: &mut Reads) -> Result<Option<&Value>> {
        let key = casefold(key);
        let mut matches = self.rows.iter().filter(|(name, _)| casefold(name) == key);
        let row = matches.next();
        if matches.next().is_some() {
            return Err(Error::format(
                "manual worker parent is missing or ambiguous",
            ));
        }
        row.map(|(_, record)| record.read(reads)).transpose()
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

fn project_tasks(value: &Value, worker_refs: bool) -> Value {
    fn project_worker(task: &Value, include_helpers: bool) -> Value {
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
                        .map(|(key, task)| (key.clone(), project_worker(task, false)))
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

    let tasks = value["tasks"].as_object().expect("validated tasks");
    let fields = tasks.iter().filter_map(|(key, task)| {
        let authorization = task.get("authorization");
        if !worker_refs && authorization.is_none() {
            return None;
        }
        let mut fields = if worker_refs {
            project_worker(task, true)
        } else {
            Value::Object(Map::new())
        };
        if let Some(authorization) = authorization {
            fields["authorization"] = authorization.clone();
        }
        Some((key.clone(), fields))
    });
    Value::Object(fields.collect())
}

/// Keep the saved evidence for both projections so the Python caller can
/// apply the same authorization and review-settings checks as for a full row.
pub(crate) fn project(value: &Value, worker_refs: bool) -> Result<Value> {
    let mut projection = Map::new();
    if !worker_refs && let Some(merges) = value.get("knowledge_merges") {
        projection.insert("knowledge_merges".to_owned(), merges.clone());
    }
    let reviews = value["reviews"].as_array().expect("validated reviews");
    let mut requests = Vec::with_capacity(reviews.len());
    for review in reviews {
        let request = &review["request"];
        let version = request["schema_version"]
            .as_u64()
            .filter(|version| (1..=4).contains(version))
            .ok_or_else(|| Error::format("unknown or malformed saved review request"))?;
        let evidence = [
            "schema_version",
            "authorization",
            "review_selection",
            "review_run_id",
        ];
        let references = if !worker_refs && version == 4 {
            ["prs", "kind"].as_slice()
        } else {
            &[]
        };
        let fields: Map<_, _> = evidence
            .iter()
            .chain(references)
            .filter_map(|&key| request.get(key).map(|v| (key.to_owned(), v.clone())))
            .collect();
        requests.push(serde_json::json!({"request": fields}));
    }
    projection.insert("tasks".to_owned(), project_tasks(value, worker_refs));
    projection.insert("reviews".to_owned(), Value::Array(requests));
    Ok(Value::Object(projection))
}
