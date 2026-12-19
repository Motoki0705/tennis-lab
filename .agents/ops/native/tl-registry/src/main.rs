mod error;
mod files;
mod json;
mod snapshot;
mod transaction;

use clap::Parser;
use error::{Error, Result};
use files::Files;
use json::Strict;
use serde::Serialize;
use serde_json::{Map, Value};
use snapshot::{Snapshot, View};
use std::io::{self, BufRead, Write};
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use transaction::{Transaction, Updates, recover};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    root_fd: Option<RawFd>,
    #[arg(long, requires = "root_fd")]
    lock_fd: Option<RawFd>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Payload<'a> {
    Empty,
    View(View<'a>),
    Row(&'a Value),
}

#[derive(Serialize)]
struct Response<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Payload<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Error>,
}

struct Server {
    files: Files,
    current: Option<Snapshot>,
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

    fn dispatch(&mut self, line: &[u8]) -> Result<Payload<'_>> {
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
                    recover(&mut self.files, false)?;
                }
                let validated = request
                    .get("validate")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                self.current = Some(Snapshot::read(&mut self.files, None, validated)?);
                Ok(Payload::View(self.current()?.view()))
            }
            "get" => {
                let key = request
                    .get("key")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::protocol("missing registry key"))?;
                let value = self.current()?.read_row(key)?;
                Ok(value.map_or(Payload::Empty, Payload::Row))
            }
            "recover_expiry" => {
                recover(&mut self.files, true)?;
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
        let response = match server.dispatch(&line) {
            Ok(result) => Response {
                result: Some(result),
                error: None,
            },
            Err(error) => Response {
                result: None,
                error: Some(error),
            },
        };
        serde_json::to_writer(&mut output, &response)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
    Ok(())
}
