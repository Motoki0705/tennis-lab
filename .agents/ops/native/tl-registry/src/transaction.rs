use crate::error::{Error, Result};
use crate::files::{BACKUP, Files, INDEX, JOURNAL, Prepared, Reads};
use crate::json::{Strict, disk_bytes};
use crate::snapshot::{Snapshot, manual_owner, record_owner, record_path, valid_session_owners};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) type Updates = BTreeMap<String, Option<Value>>;
const EXPIRY_JOURNAL: u8 = 1;
const OWNERSHIP_JOURNAL: u8 = 2;

struct Change {
    path: String,
    after: Value,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Journal {
    schema_version: u8,
    changes: Vec<JournalEntry>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct JournalEntry {
    path: String,
    before: Option<Value>,
    after: Value,
}

fn legacy(snapshot: &Snapshot, updates: &Updates, reads: &mut Reads) -> Result<Value> {
    let mut rows = BTreeMap::new();
    for (key, row) in &snapshot.rows {
        if !updates.contains_key(key) {
            rows.insert(key, row.read(reads)?);
        }
    }
    for (key, row) in updates {
        if let Some(row) = row {
            rows.insert(key, row);
        }
    }
    Ok(json!({"version": 1, "parents": rows}))
}

fn plan(
    snapshot: &Snapshot,
    updates: &Updates,
    version: u8,
    reads: &mut Reads,
) -> Result<Vec<Change>> {
    let mut owners = BTreeMap::new();
    let mut changes = Vec::new();
    for (key, current) in &snapshot.rows {
        if !updates.contains_key(key) {
            owners.insert(key.as_str(), current.owner().clone());
            if version == 2 && (snapshot.version == 1 || current.disk_key != *key) {
                changes.push(Change {
                    path: record_path(key),
                    after: current.read(reads)?.clone(),
                });
            }
        }
    }
    for (key, update) in updates {
        if let Some(row) = update {
            owners.insert(key, record_owner(key, row)?);
            if version == 2 {
                let old = snapshot.rows.get(key);
                let unchanged = if let Some(old) = old {
                    snapshot.version == 2 && old.disk_key == *key && row == old.read(reads)?
                } else {
                    false
                };
                if !unchanged {
                    changes.push(Change {
                        path: record_path(key),
                        after: row.clone(),
                    });
                }
            }
        }
    }
    if !valid_session_owners(owners.iter().map(|(&key, owner)| (key, owner)), |key| {
        let record = match updates.get(key).and_then(Option::as_ref) {
            Some(row) => row,
            None => snapshot.rows[key].read(reads)?,
        };
        Ok(manual_owner(record))
    })? {
        return Err(Error::format(
            "registry contains multiple active parents for one session",
        ));
    }
    let next = if version == 1 {
        legacy(snapshot, updates, reads)?
    } else {
        json!({"version": 2, "parents": owners})
    };
    if snapshot.split_index.as_ref() != Some(&next) {
        changes.push(Change {
            path: INDEX.to_owned(),
            after: next,
        });
    }
    Ok(changes)
}

pub(crate) struct Transaction {
    journal: Option<Prepared>,
    expiry: bool,
    records: Vec<(Prepared, Option<Prepared>)>,
    index: Option<Prepared>,
}

impl Transaction {
    pub fn prepare(
        files: &mut Files,
        snapshot: &Snapshot,
        updates: &Updates,
        migrate: bool,
        expiry: bool,
        reads: &mut Reads,
    ) -> Result<Self> {
        require_clear_journal(files)?;
        if !snapshot.matches(files)? {
            return Err(Error::conflict(
                "parent registry changed before save; retry the command",
            ));
        }
        let migrate = migrate && snapshot.version == 1;
        let version = if migrate { 2 } else { snapshot.version };
        let changes = plan(snapshot, updates, version, reads)?;
        if migrate {
            let original = legacy(snapshot, updates, reads)?;
            match files.read_json(BACKUP, reads)? {
                None => files.prepare(BACKUP, &disk_bytes(&original))?.publish()?,
                Some(saved) if saved == original => {}
                Some(_) => {
                    return Err(Error::format(
                        "migration backup exists for different state; inspect before retry",
                    ));
                }
            }
        }
        // Check an unsafe index or its temporary entries before preparing any
        // records. The index is still published last.
        let index = changes
            .last()
            .filter(|change| change.path == INDEX)
            .map(|change| files.prepare(INDEX, &disk_bytes(&change.after)))
            .transpose()?;
        let needs_parent_directory = changes.iter().any(|change| change.path != INDEX);
        let journaled = expiry || needs_parent_directory && index.is_some();
        if needs_parent_directory {
            files.ensure_parents(true)?;
        }
        let mut records = Vec::new();
        let mut entries = Vec::new();
        for Change { path, after } in changes {
            let previous = if path != INDEX || journaled {
                files
                    .pin(&path)?
                    .map(|file| file.bytes(&path, reads))
                    .transpose()?
            } else {
                None
            };
            if path != INDEX {
                let backup = previous
                    .as_ref()
                    .map(|bytes| files.prepare(&path, bytes))
                    .transpose()?;
                let update = files.prepare(&path, &disk_bytes(&after))?;
                records.push((update, backup));
            }
            if journaled {
                let before = previous
                    .map(|bytes| serde_json::from_slice::<Strict>(&bytes).map(|strict| strict.0))
                    .transpose()
                    .map_err(|err| Error::registry("registry_json", &path, err.to_string()))?;
                if before.as_ref() != Some(&after) {
                    entries.push(JournalEntry {
                        path,
                        before,
                        after,
                    });
                }
            }
        }
        let journal = if entries.is_empty() {
            None
        } else {
            let payload = serde_json::to_value(Journal {
                schema_version: if expiry {
                    EXPIRY_JOURNAL
                } else {
                    OWNERSHIP_JOURNAL
                },
                changes: entries,
            })
            .expect("journal serializes as JSON");
            Some(files.prepare(JOURNAL, &disk_bytes(&payload))?)
        };
        Ok(Self {
            journal,
            expiry,
            records,
            index,
        })
    }

    pub fn publish(&self, files: &Files, snapshot: &Snapshot) -> Result<()> {
        require_clear_journal(files)?;
        if !snapshot.matches(files)? {
            return Err(Error::conflict(
                "parent registry changed before publication; retry the command",
            ));
        }
        if let Some(journal) = &self.journal {
            journal.publish()?;
            files.fsync_directories()?;
        }
        let mut published = 0;
        let result = (|| {
            for (update, _) in &self.records {
                update.publish()?;
                published += 1;
            }
            if let Some(index) = &self.index {
                if self.journal.is_some() {
                    files.fsync_directories()?;
                }
                index.publish()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            for (update, backup) in self.records[..published].iter().rev() {
                update.restore(backup.as_ref())?;
            }
            if self.journal.is_some() && !self.expiry {
                files.fsync_directories()?;
                files.remove_journal()?;
            }
            return Err(error);
        }
        if self.journal.is_some() {
            files.fsync_directories()?;
            files.remove_journal()?;
        }
        Ok(())
    }
}

fn journal_error(version: u8, detail: &'static str) -> Error {
    let reason = if version == OWNERSHIP_JOURNAL {
        "registry_ownership_journal"
    } else {
        "registry_expiry_journal"
    };
    Error::registry(reason, JOURNAL, detail)
}

pub(crate) fn require_clear_journal(files: &Files) -> Result<()> {
    files.locked()?;
    if files.stat(JOURNAL)?.is_some() {
        return Err(journal_error(
            EXPIRY_JOURNAL,
            "the worktree expiry transaction must be recovered before writing the parent registry",
        ));
    }
    Ok(())
}

fn valid_target(path: &str) -> bool {
    path == INDEX
        || path
            .strip_prefix("parents/")
            .and_then(|p| p.strip_suffix(".json"))
            .is_some_and(|hash| {
                hash.len() == 64
                    && hash
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
}

impl Journal {
    fn parse(value: Value) -> Result<Self> {
        let version = value["schema_version"].as_u64().unwrap_or_default();
        let invalid = || {
            journal_error(
                if version == u64::from(OWNERSHIP_JOURNAL) {
                    OWNERSHIP_JOURNAL
                } else {
                    EXPIRY_JOURNAL
                },
                "invalid parent registry transaction journal",
            )
        };
        let journal: Self = serde_json::from_value(value).map_err(|_| invalid())?;
        let mut paths = BTreeSet::new();
        if !matches!(journal.schema_version, EXPIRY_JOURNAL | OWNERSHIP_JOURNAL)
            || journal.changes.iter().any(|change| {
                !valid_target(&change.path)
                    || !paths.insert(&change.path)
                    || !change.after.is_object()
                    || change
                        .before
                        .as_ref()
                        .is_some_and(|value| !value.is_object())
            })
        {
            return Err(invalid());
        }
        if journal.schema_version == OWNERSHIP_JOURNAL
            && (journal.changes.len() < 2
                || !journal.changes.last().is_some_and(|index| {
                    index.path == INDEX
                        && index.after["version"] == 2
                        && index.before.as_ref() != Some(&index.after)
                }))
        {
            return Err(invalid());
        }
        Ok(journal)
    }

    fn observed_after(&self, change: &JournalEntry, current: Option<&Value>) -> Result<bool> {
        if current == Some(&change.after) {
            Ok(true)
        } else if current == change.before.as_ref() {
            Ok(false)
        } else {
            Err(journal_error(
                self.schema_version,
                "registry transaction conflicts with observed parent state",
            ))
        }
    }

    fn observe(
        &self,
        files: &mut Files,
        index: Option<&Value>,
        reads: &mut Reads,
    ) -> Result<Vec<bool>> {
        if self.changes.iter().any(|change| change.path != INDEX) {
            files.ensure_parents(false)?;
        }
        // Check every affected file before replacing or projecting any record.
        self.changes
            .iter()
            .map(|change| {
                if change.path == INDEX {
                    self.observed_after(change, index)
                } else {
                    let current = files.read_json(&change.path, reads)?;
                    self.observed_after(change, current.as_ref())
                }
            })
            .collect()
    }
}

impl JournalEntry {
    fn committed_value(self, index_published: bool) -> Option<Value> {
        if index_published {
            Some(self.after)
        } else {
            self.before
        }
    }
}

pub(crate) fn ownership_rows(
    files: &mut Files,
    index: &Value,
    reads: &mut Reads,
) -> Result<BTreeMap<String, Value>> {
    let Some(value) = files.read_json(JOURNAL, reads)? else {
        return Ok(BTreeMap::new());
    };
    if value["schema_version"] == EXPIRY_JOURNAL {
        return Ok(BTreeMap::new());
    }
    let journal = Journal::parse(value)?;
    let observed = journal.observe(files, Some(index), reads)?;
    let index_published = observed[observed.len() - 1];
    Ok(journal
        .changes
        .into_iter()
        .filter_map(|change| {
            if change.path == INDEX {
                return None;
            }
            let path = change.path.clone();
            change
                .committed_value(index_published)
                .map(|value| (path, value))
        })
        .collect())
}

pub(crate) fn recover(files: &mut Files, reads: &mut Reads, expiry: bool) -> Result<()> {
    files.locked()?;
    let Some(value) = files.read_json(JOURNAL, reads)? else {
        return Ok(());
    };
    let journal = Journal::parse(value)?;
    if journal.schema_version == EXPIRY_JOURNAL && !expiry {
        return require_clear_journal(files);
    }
    let index = files.read_json(INDEX, reads)?;
    let observed = journal.observe(files, index.as_ref(), reads)?;
    // Only the expiry protocol commits at journal publication. An ordinary
    // ownership change commits when its index is published.
    let committed = journal.schema_version == EXPIRY_JOURNAL || observed[observed.len() - 1];
    for (change, applied) in journal.changes.into_iter().zip(observed) {
        if applied == committed {
            continue;
        }
        let path = change.path.clone();
        files.verify()?;
        match change.committed_value(committed) {
            Some(value) => {
                if path != INDEX {
                    files.ensure_parents(true)?;
                }
                files.prepare(&path, &disk_bytes(&value))?.publish()?;
            }
            None => files.remove(&path)?,
        }
    }
    files.fsync_directories()?;
    files.remove_journal()
}
