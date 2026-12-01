use crate::command::capture;
use anyhow::{Result, bail, ensure};
use serde_json::{Value, json};
use std::io::Read;
use std::path::Path;
use std::process::Command;
use std::time::Duration;
use tl_core::contract::{
    Config, EntryTable, Manifest, SCHEMA, Verification, VerificationStatus, require_python_module,
};
use tl_core::files::Layout;
use tl_core::process::{PythonEnvironment, now};

pub const REGISTRY_LOCK_BUSY: &str = "registry_lock_busy";
const STATE_INCOMPATIBLE: &str = "state_incompatible";
const OUTPUT_LIMIT: u64 = 1024 * 1024;
const BOARD_PROTOCOL: u32 = 1;

fn board_protocol(root: &Path) -> Result<Option<u32>> {
    let protocol = EntryTable::read(root)?.board_migration_protocol;
    ensure!(
        protocol.is_none_or(|version| version == BOARD_PROTOCOL),
        "unsupported board migration protocol"
    );
    Ok(protocol)
}

fn command(
    layout: &Layout,
    config: &Config,
    manifest: &Manifest,
    root: &Path,
    protocol: Option<u32>,
) -> Result<Command> {
    let mut command = Command::new(&config.python);
    command
        .current_dir(root)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args(["-P", "-m", "runtime.verify", "--json"]);
    if let Some(version) = protocol {
        command
            .arg("--board-migration-protocol")
            .arg(version.to_string());
    }
    PythonEnvironment::new(
        layout,
        config,
        root,
        Some((&manifest.id, &manifest.source_sha)),
        None,
        None,
    )?
    .apply(&mut command);
    Ok(command)
}

fn passed(value: &Value) -> bool {
    value["schema_version"].as_u64() == Some(u64::from(SCHEMA))
        && value["status"] == "passed"
        && value["reason"] == "passed"
        && value["checks"].is_object()
}

pub fn check(layout: &Layout, config: &Config, manifest: &Manifest) -> Result<Verification> {
    use VerificationStatus::{Held, Passed, Rejected};
    let root = layout.generations().join(&manifest.id);
    let protocol =
        match require_python_module(&root, "runtime.verify").and_then(|()| board_protocol(&root)) {
            Ok(protocol) => protocol,
            Err(error) => {
                return Ok(Verification {
                    status: Rejected,
                    checks: Value::Null,
                    at: now(),
                    reason: Some("verification_failed".into()),
                    detail: Some(format!("{error:#}")),
                });
            }
        };
    let mut command = command(layout, config, manifest, &root, protocol)?;
    let result = capture(&mut command, "runtime.verify", Duration::from_secs(120))?;
    let (mut status, mut reason) = match result.status.code() {
        Some(0) => (Passed, None),
        Some(1) => (Rejected, Some("verification_failed")),
        Some(3) => (Held, Some(STATE_INCOMPATIBLE)),
        Some(4) => (Held, Some("dependency_mismatch")),
        Some(75) => (Held, Some(REGISTRY_LOCK_BUSY)),
        _ => bail!(
            "runtime.verify returned {}: {}",
            result.status,
            result.stderr.trim()
        ),
    };
    let mut stdout = Vec::new();
    result.stdout.take(OUTPUT_LIMIT).read_to_end(&mut stdout)?;
    let (checks, detail) = match serde_json::from_slice::<Value>(&stdout) {
        Ok(mut value)
            if status != Passed
                || (passed(&value)
                    && match protocol {
                        Some(_) => value["checks"]["board_migration_required"].is_boolean(),
                        None => value["checks"]["board_migration_required"] != true,
                    }) =>
        {
            let detail = value
                .get("detail")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let checks = value
                .as_object_mut()
                .and_then(|fields| fields.remove("checks"))
                .unwrap_or(value);
            (checks, detail)
        }
        _ if status == Passed => {
            status = Rejected;
            reason = Some("verification_failed");
            (
                Value::Null,
                Some("invalid success result from runtime.verify".into()),
            )
        }
        _ => {
            let stderr = result.stderr.trim();
            let detail = (!stderr.is_empty()).then(|| stderr.to_owned());
            (
                json!({"stdout": String::from_utf8_lossy(&stdout), "stderr": stderr}),
                detail,
            )
        }
    };
    Ok(Verification {
        status,
        checks,
        at: now(),
        reason: reason.map(str::to_owned),
        detail,
    })
}

pub fn migrate_board(
    layout: &Layout,
    config: &Config,
    manifest: &Manifest,
    verification: &mut Verification,
) -> Result<()> {
    let root = layout.generations().join(&manifest.id);
    let protocol = board_protocol(&root)?;
    if protocol.is_none() {
        return Ok(());
    }
    let mut command = command(layout, config, manifest, &root, protocol)?;
    command.arg("--migrate-board");
    let result = capture(
        &mut command,
        "board activation migration",
        Duration::from_secs(120),
    )?;
    let response = serde_json::from_reader::<_, Value>(result.stdout.take(OUTPUT_LIMIT));
    match (result.status.code(), response) {
        (Some(0), Ok(value))
            if passed(&value) && value["checks"]["board_migration"] == "passed" =>
        {
            verification.checks["board_migration"] = json!("passed");
        }
        (Some(3), Ok(value))
            if value["schema_version"].as_u64() == Some(u64::from(SCHEMA))
                && value["status"] == "failed"
                && value["reason"] == STATE_INCOMPATIBLE =>
        {
            verification.status = VerificationStatus::Held;
            verification.reason = Some(STATE_INCOMPATIBLE.into());
            verification.detail = Some(
                value["detail"]
                    .as_str()
                    .unwrap_or("board/board.sqlite3: activation migration failed")
                    .to_owned(),
            );
        }
        _ => bail!(
            "board/board.sqlite3: invalid activation migration result ({})",
            result.status
        ),
    }
    verification.at = now();
    Ok(())
}
