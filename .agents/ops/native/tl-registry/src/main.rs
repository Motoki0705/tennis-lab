mod error;
mod files;
mod json;
mod snapshot;
mod transaction;

use clap::Parser;
use error::{Error, Result};
use files::{Files, Reads};
use json::Strict;
use serde::Serialize;
use serde_json::{Map, Value};
use snapshot::{Owner, Snapshot, View, manual_owner, project, valid_session_owners};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use transaction::{Transaction, Updates, recover, require_clear_journal};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    root_fd: Option<RawFd>,
    #[arg(long, requires = "root_fd")]
    lock_fd: Option<RawFd>,
    #[arg(long)]
    metrics: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Payload<'a> {
    Empty,
    View(View<'a>),
    Row(&'a Value),
    Projection(BTreeMap<String, Value>),
    Changed(&'a BTreeSet<String>),
    Observation {
        view: View<'a>,
        changed: BTreeSet<String>,
    },
    Equal(bool),
}

#[derive(Serialize)]
struct Response<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Payload<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Error>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    reads: &'a Vec<(String, usize, f64)>,
}

struct Server {
    files: Files,
    current: Option<Snapshot>,
    candidate: Option<(Snapshot, BTreeSet<String>)>,
    pending: Option<Transaction>,
}

fn updates(mut value: Value) -> Result<Updates> {
    value
        .as_object_mut()
        .map(std::mem::take)
        .map(|fields| {
            fields
                .into_iter()
                .map(|(key, value)| (key, if value.is_null() { None } else { Some(value) }))
                .collect()
        })
        .ok_or_else(|| Error::protocol("updates must be an object"))
}

fn registry_changed() -> Error {
    Error::conflict(
        "parent registry changed during GitHub retrieval; retry the command to fetch current state",
    )
}

impl Server {
    fn current(&self) -> Result<&Snapshot> {
        self.current
            .as_ref()
            .ok_or_else(|| Error::protocol("registry is not loaded"))
    }

    fn validated(&self) -> Result<&Snapshot> {
        self.current().and_then(|snapshot| {
            if snapshot.validated {
                Ok(snapshot)
            } else {
                Err(Error::protocol(
                    "operation requires a validated registry view",
                ))
            }
        })
    }

    fn suspend(&self) -> Result<()> {
        require_clear_journal(&self.files)?;
        if !self.validated()?.matches(&self.files)? {
            return Err(registry_changed());
        }
        Ok(())
    }

    fn observe(&mut self, reads: &mut Reads) -> Result<Payload<'_>> {
        if self.files.writable() {
            return Err(Error::protocol(
                "observation requires a read-only registry view",
            ));
        }
        self.validated()?;
        let after = Snapshot::read(&mut self.files, self.current.as_ref(), true, reads)?;
        let changed = self.current()?.changed(&after, reads)?;
        self.current = Some(after);
        Ok(Payload::Observation {
            view: self.current()?.view(),
            changed,
        })
    }

    fn refresh(&mut self, focus: Option<&str>, reads: &mut Reads) -> Result<Payload<'_>> {
        recover(&mut self.files, reads, false)?;
        if self.validated()?.matches(&self.files)? {
            return Ok(Payload::Empty);
        }
        let after = Snapshot::read(&mut self.files, self.current.as_ref(), true, reads)?;
        let before = self.current()?;
        if before.version != after.version {
            return Err(registry_changed());
        }
        let changed = before.changed(&after, reads)?;
        if changed.is_empty() {
            self.current = Some(after);
            return Ok(Payload::Empty);
        }
        if focus.is_none_or(|key| changed.contains(key)) {
            return Err(registry_changed());
        }
        let (_, keys) = self.candidate.insert((after, changed));
        Ok(Payload::Changed(keys))
    }

    fn accept(
        &mut self,
        local: Updates,
        owners: Updates,
        reads: &mut Reads,
    ) -> Result<Payload<'_>> {
        self.files.locked()?;
        let (after, changed) = self
            .candidate
            .take()
            .ok_or_else(|| Error::protocol("no refresh to accept"))?;
        let before = self.current()?;
        for (key, update) in &local {
            if !changed.contains(key) {
                return Err(Error::protocol("refresh contains an unexpected local row"));
            }
            if before.read_row(key, reads)? != update.as_ref() {
                return Err(Error::conflict("concurrent changes to a peer parent"));
            }
        }
        let mut merged: BTreeMap<_, _> = after
            .rows
            .iter()
            .map(|(key, row)| (key.as_str(), row.owner().clone()))
            .collect();
        for (key, value) in &owners {
            if !changed.contains(key) {
                if let Some(owner) = value {
                    merged.insert(key, Owner::from_record(key, owner)?);
                } else {
                    merged.remove(key.as_str());
                }
            }
        }
        if !valid_session_owners(merged.iter().map(|(&key, owner)| (key, owner)), |key| {
            let value = if let Some(owner) = owners.get(key).and_then(Option::as_ref)
                && !changed.contains(key)
            {
                owner
            } else {
                after.rows[key].read(reads)?
            };
            Ok(manual_owner(value))
        })? {
            return Err(Error::conflict("another parent claimed the same session"));
        }
        self.current = Some(after);
        Ok(Payload::View(self.current()?.view()))
    }

    fn dispatch(&mut self, line: &[u8], reads: &mut Reads) -> Result<Payload<'_>> {
        let Strict(mut value) = serde_json::from_slice(line)
            .map_err(|_| Error::protocol("invalid registry request JSON"))?;
        let request = value
            .as_object_mut()
            .ok_or_else(|| Error::protocol("request must be an object"))?;
        let op = request
            .remove("op")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or_else(|| Error::protocol("registry request is missing an operation"))?;
        let take = |request: &mut Map<String, Value>, field| {
            request
                .remove(field)
                .ok_or_else(|| Error::protocol("missing registry request field"))
        };
        match op.as_str() {
            "load" => {
                if self.files.writable() {
                    recover(&mut self.files, reads, false)?;
                }
                let validated = request
                    .get("validate")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                self.current = Some(Snapshot::read(&mut self.files, None, validated, reads)?);
                Ok(Payload::View(self.current()?.view()))
            }
            "get" => {
                let key = request
                    .get("key")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::protocol("missing registry key"))?;
                let snapshot = self.current()?;
                let value = if request.get("casefold").and_then(Value::as_bool) == Some(true) {
                    snapshot.read_folded_row(key, reads)?
                } else {
                    snapshot.read_row(key, reads)?
                };
                Ok(value.map_or(Payload::Empty, Payload::Row))
            }
            "worker_tasks" | "review_refs" => {
                let keys = request
                    .get("keys")
                    .and_then(Value::as_array)
                    .ok_or_else(|| Error::protocol("missing projection keys"))?;
                let snapshot = self.validated()?;
                let mut projection = BTreeMap::new();
                for key in keys {
                    let key = key
                        .as_str()
                        .ok_or_else(|| Error::protocol("invalid projection key"))?;
                    let row = snapshot
                        .read_row(key, reads)?
                        .ok_or_else(|| Error::protocol("unknown projection key"))?;
                    let value = project(row, op == "worker_tasks")?;
                    projection.insert(key.to_owned(), value);
                }
                Ok(Payload::Projection(projection))
            }
            "suspend" => {
                self.suspend()?;
                Ok(Payload::Empty)
            }
            "observe" => self.observe(reads),
            "refresh" => self.refresh(request.get("focus").and_then(Value::as_str), reads),
            "accept" => self.accept(
                updates(take(request, "local")?)?,
                updates(take(request, "owners")?)?,
                reads,
            ),
            "compare" => {
                let encoded = request
                    .get("expected_json")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::protocol("missing registry checkpoint"))?;
                let Strict(expected) = serde_json::from_str(encoded)
                    .map_err(|_| Error::protocol("invalid registry checkpoint"))?;
                Ok(Payload::Equal(Some(&expected) == request.get("live")))
            }
            "recover_expiry" => {
                recover(&mut self.files, reads, true)?;
                Ok(Payload::Empty)
            }
            "prepare" => {
                if self.pending.is_some() {
                    return Err(Error::protocol("a registry save is already prepared"));
                }
                let changes = updates(take(request, "updates")?)?;
                let migrate = request
                    .get("migrate")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let expiry = request
                    .get("expiry")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let snapshot = self
                    .current
                    .as_ref()
                    .filter(|snapshot| snapshot.validated)
                    .ok_or_else(|| Error::protocol("registry is not loaded"))?;
                self.pending = Some(Transaction::prepare(
                    &mut self.files,
                    snapshot,
                    &changes,
                    migrate,
                    expiry,
                    reads,
                )?);
                Ok(Payload::Empty)
            }
            "publish" => {
                let pending = self
                    .pending
                    .take()
                    .ok_or_else(|| Error::protocol("no prepared registry save"))?;
                pending.publish(&self.files, self.validated()?)?;
                self.current = Some(Snapshot::read(
                    &mut self.files,
                    self.current.as_ref(),
                    true,
                    reads,
                )?);
                Ok(Payload::View(self.current()?.view()))
            }
            _ => Err(Error::protocol("unknown registry operation")),
        }
    }
}

fn inherited_fd(fd: RawFd) -> io::Result<OwnedFd> {
    // The launcher passes directory and lock descriptors outside stdin/out/err.
    // Check that the descriptor is live before taking sole ownership of it.
    if fd < 3 || unsafe { libc::fcntl(fd, libc::F_GETFD) } < 0 {
        return Err(io::Error::other("invalid inherited registry descriptor"));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    if args.root_fd.is_some() && args.root_fd == args.lock_fd {
        return Err(io::Error::other("registry descriptors must be distinct"));
    }
    let root = args.root_fd.map(inherited_fd).transpose()?;
    let lock = args.lock_fd.map(inherited_fd).transpose()?;
    let mut server = Server {
        files: Files::new(root, lock),
        current: None,
        candidate: None,
        pending: None,
    };
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut line = Vec::new();
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let mut reads = Reads {
            enabled: args.metrics,
            ..Reads::default()
        };
        let response = match server.dispatch(&line, &mut reads) {
            Ok(result) => Response {
                result: Some(result),
                error: None,
                reads: &reads.entries,
            },
            Err(error) => Response {
                result: None,
                error: Some(error),
                reads: &reads.entries,
            },
        };
        serde_json::to_writer(&mut output, &response)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
    Ok(())
}
