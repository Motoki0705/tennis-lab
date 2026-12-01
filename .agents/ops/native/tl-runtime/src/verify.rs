use crate::command::capture;
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::io::Read;
use std::process::Command;
use std::time::Duration;
use tl_core::contract::{
    Config, Manifest, Verification, VerificationStatus, require_python_module,
};
use tl_core::files::Layout;
use tl_core::process::{PythonEnvironment, now};

pub const REGISTRY_LOCK_BUSY: &str = "registry_lock_busy";
const STATE_INCOMPATIBLE: &str = "state_incompatible";
const OUTPUT_LIMIT: u64 = 1024 * 1024;

pub fn for_activation(
    layout: &Layout,
    config: &Config,
    manifest: &Manifest,
) -> Result<Verification> {
    use VerificationStatus::{Held, Passed, Rejected};
    let root = layout.generations().join(&manifest.id);
    if let Err(error) = require_python_module(&root, "runtime.verify") {
        return Ok(Verification {
            status: Rejected,
            checks: Value::Null,
            at: now(),
            reason: Some("verification_failed".into()),
            detail: Some(format!("{error:#}")),
        });
    }
    let mut command = Command::new(&config.python);
    command
        .current_dir(&root)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("TL_RUNTIME_BOARD_MIGRATION_SUPPORTED", "1")
        .args(["-P", "-m", "runtime.verify", "--json"]);
    PythonEnvironment::new(
        layout,
        config,
        &root,
        Some((&manifest.id, &manifest.source_sha)),
        None,
        None,
    )?
    .apply(&mut command);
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
        Ok(mut value) if status != Passed || value["checks"].is_object() => {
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
    let mut verification = Verification {
        status,
        checks,
        at: now(),
        reason: reason.map(str::to_owned),
        detail,
    };
    if verification.status == Passed {
        match verification.checks.get("board_migration_required") {
            Some(Value::Bool(true)) => match migrate_board(&mut command) {
                Some(detail) => {
                    verification.status = Held;
                    verification.reason = Some(STATE_INCOMPATIBLE.into());
                    verification.detail = Some(detail);
                }
                None => verification.checks["board_migration"] = json!("passed"),
            },
            None | Some(Value::Bool(false)) => {}
            Some(_) => {
                verification.status = Rejected;
                verification.reason = Some("verification_failed".into());
                verification.detail = Some("invalid board_migration_required from verifier".into());
            }
        }
    }
    Ok(verification)
}

fn migrate_board(command: &mut Command) -> Option<String> {
    const BOARD: &str = "board/board.sqlite3";
    command.arg("--migrate-board");
    let Ok(result) = capture(
        command,
        "board activation migration",
        Duration::from_secs(120),
    ) else {
        return Some(format!(
            "{BOARD}: activation migration could not run or timed out"
        ));
    };
    let response = serde_json::from_reader::<_, Value>(result.stdout.take(OUTPUT_LIMIT)).ok();
    if result.status.success()
        && response.as_ref().is_some_and(|value| {
            value["status"] == "passed" && value["checks"]["board_migration"] == "passed"
        })
    {
        return None;
    }
    // Only the migration command's structured diagnostic is safe to surface.
    if result.status.code() == Some(3)
        && let Some(detail) = response.as_ref().and_then(|value| value["detail"].as_str())
    {
        return Some(detail.to_owned());
    }
    Some(format!(
        "{BOARD}: activation migration failed ({})",
        result.status
    ))
}
