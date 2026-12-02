use crate::error::{Error, Result};
use crate::files::{BACKUP, Files, INDEX, JOURNAL, Prepared, Reads};
use crate::json::{Strict, disk_bytes};
use crate::snapshot::{Snapshot, manual_owner, record_owner, record_path, valid_session_owners};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) type Updates = BTreeMap<String, Option<Value>>;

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
        if needs_parent_directory {
            files.ensure_parents(true)?;
        }
        let mut records = Vec::new();
        let mut entries = Vec::new();
        for Change { path, after } in changes {
            let previous = if path != INDEX || expiry {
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
            if expiry {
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
                schema_version: 1,
                changes: entries,
            })
            .expect("journal serializes as JSON");
            Some(files.prepare(JOURNAL, &disk_bytes(&payload))?)
        };
        Ok(Self {
            journal,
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
                index.publish()?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            for (update, backup) in self.records[..published].iter().rev() {
                update.restore(backup.as_ref())?;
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

fn journal_error(detail: &'static str) -> Error {
    Error::registry("registry_expiry_journal", JOURNAL, detail)
}

pub(crate) fn require_clear_journal(files: &Files) -> Result<()> {
    files.locked()?;
    if files.stat(JOURNAL)?.is_some() {
        return Err(journal_error(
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

pub(crate) fn recover_expiry(files: &mut Files, reads: &mut Reads) -> Result<()> {
    files.locked()?;
    let Some(value) = files.read_json(JOURNAL, reads)? else {
        return Ok(());
    };
    let journal = serde_json::from_value::<Journal>(value)
        .map_err(|_| journal_error("invalid worktree expiry registry transaction"))?;
    if journal.schema_version != 1 {
        return Err(journal_error(
            "invalid worktree expiry registry transaction",
        ));
    }
    if journal
        .changes
        .iter()
        .any(|change| !valid_target(&change.path) || !change.after.is_object())
    {
        return Err(journal_error(
            "invalid worktree expiry registry transaction path",
        ));
    }
    if journal.changes.iter().any(|change| change.path != INDEX) {
        files.ensure_parents(false)?;
    }
    let mut pending = Vec::new();
    for change in journal.changes {
        let current = files.read_json(&change.path, reads)?;
        if current.as_ref() == Some(&change.after) {
            continue;
        }
        if current != change.before {
            return Err(journal_error(
                "expiry transaction conflicts with newer parent state",
            ));
        }
        pending.push(change);
    }
    for change in pending {
        if change.path != INDEX {
            files.ensure_parents(true)?;
        }
        files.verify()?;
        files
            .prepare(&change.path, &disk_bytes(&change.after))?
            .publish()?;
    }
    files.fsync_directories()?;
    files.remove_journal()
}
