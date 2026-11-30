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

pub fn run(layout: &Layout, config: &Config, manifest: &Manifest) -> Result<Verification> {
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
    let (status, reason) = match result.status.code() {
        Some(0) => (Passed, None),
        Some(1) => (Rejected, Some("verification_failed")),
        Some(3) => (Held, Some("state_incompatible")),
        Some(4) => (Held, Some("dependency_mismatch")),
        Some(75) => (Held, Some(REGISTRY_LOCK_BUSY)),
        _ => bail!(
            "runtime.verify returned {}: {}",
            result.status,
            result.stderr.trim()
        ),
    };
    let mut stdout = Vec::new();
    result.stdout.take(1024 * 1024).read_to_end(&mut stdout)?;
    let (checks, detail) = match serde_json::from_slice::<Value>(&stdout) {
        Ok(mut value) => {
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
        Err(_) => {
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
