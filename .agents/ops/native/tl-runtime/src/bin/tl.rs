use serde_json::json;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use tl_core::contract::{
    Config, EntryTable, LAUNCH_PROTOCOL, Manifest, generation_seq, read_pointer,
};
use tl_core::files::{Layout, keep_on_exec, open_generation};
use tl_core::process::{PythonEnvironment, as_utf8, monotonic_ns};
use tl_core::state::ACTIVE;

type LaunchError = (&'static str, String);

fn failure(code: &'static str, detail: impl std::fmt::Display) -> LaunchError {
    (code, detail.to_string())
}

fn launch(started_ns: u64) -> Result<(), LaunchError> {
    let mut args = env::args_os().skip(1);
    let first = args
        .next()
        .ok_or_else(|| failure("entry_missing", "expected an entry name"))?;
    let layout = Layout::from_env().map_err(|e| failure("config_missing", e))?;
    let config = Config::read(&layout).map_err(|e| failure("config_missing", format!("{e:#}")))?;
    if !config.repo_root.is_dir() {
        return Err(failure(
            "config_missing",
            "configured repo_root is unavailable",
        ));
    }

    let gc_guard = layout
        .gc_lock()
        .map_err(|e| failure("active_generation_invalid", format!("{e:#}")))?;
    gc_guard
        .lock_shared()
        .map_err(|e| failure("active_generation_invalid", e))?;

    let entry_arg = |value: Option<OsString>| {
        value.ok_or_else(|| failure("entry_missing", "expected an entry name"))
    };
    let (root, manifest, generation_guard, entry) = if first == "--dev" {
        let source = args
            .next()
            .ok_or_else(|| failure("active_generation_invalid", "--dev requires a source_root"))?;
        let root =
            fs::canonicalize(&source).map_err(|e| failure("active_generation_invalid", e))?;
        (root, None, None, entry_arg(args.next())?)
    } else {
        let (id, entry) = if first == "--generation" {
            let id = args
                .next()
                .and_then(|value| value.into_string().ok())
                .filter(|id| generation_seq(id).is_some())
                .ok_or_else(|| {
                    failure(
                        "active_generation_invalid",
                        "--generation requires a valid id",
                    )
                })?;
            (id, entry_arg(args.next())?)
        } else {
            if first.as_encoded_bytes().starts_with(b"-") {
                return Err(failure(
                    "entry_missing",
                    "expected <entry>, --generation or --dev",
                ));
            }
            let id = read_pointer(&layout, ACTIVE)
                .map_err(|e| failure("active_generation_invalid", format!("{e:#}")))?
                .ok_or_else(|| failure("no_active_generation", "active is missing"))?;
            (id, first)
        };
        let root: PathBuf = layout.generations().join(&id);
        let guard = open_generation(&root)
            .map_err(|e| failure("active_generation_invalid", format!("{e:#}")))?;
        let manifest = Manifest::read(&root, &id)
            .map_err(|e| failure("active_generation_invalid", format!("{e:#}")))?;
        if manifest.launch_protocol != LAUNCH_PROTOCOL {
            return Err(failure(
                "launch_protocol_mismatch",
                format!(
                    "expected {LAUNCH_PROTOCOL}, found {}",
                    manifest.launch_protocol
                ),
            ));
        }
        manifest
            .require_passed()
            .map_err(|e| failure("active_generation_invalid", e))?;
        guard
            .lock_shared()
            .map_err(|e| failure("active_generation_invalid", e))?;
        (root, Some(manifest), Some(guard), entry)
    };
    let table = EntryTable::read(&root).map_err(|e| failure("entry_missing", format!("{e:#}")))?;
    let entry = as_utf8(&entry).map_err(|e| failure("entry_missing", e))?;
    let module = table
        .module(entry)
        .map_err(|e| failure("entry_missing", e))?;
    let generation = manifest
        .as_ref()
        .map(|m| (m.id.as_str(), m.source_sha.as_str()));
    let environment = PythonEnvironment::new(&layout, &config, &root, generation, Some(started_ns))
        .map_err(|e| failure("exec_failed", e))?;
    if let Some(guard) = &generation_guard {
        // Linux closes gc.lock before the new environment is readable in /proc.
        // Keep the selected directory locked across that boundary.
        keep_on_exec(guard).map_err(|e| failure("exec_failed", e))?;
    }
    environment
        .exec(&config.python, module, args)
        .map_err(|e| failure("exec_failed", format!("{e:#}")))
}

fn main() -> ExitCode {
    let result = monotonic_ns()
        .map_err(|e| failure("exec_failed", e))
        .and_then(launch);
    if let Err((code, detail)) = result {
        eprintln!(
            "{}",
            json!({"error": "tl_launch_failed", "code": code, "detail": detail})
        );
        return ExitCode::from(78);
    }
    ExitCode::SUCCESS
}
