mod support;

use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, symlink};
use std::process::{Command, Output, Stdio};
use std::sync::Barrier;
use std::time::{Duration, Instant};
use support::*;

#[test]
fn launcher_preserves_argv_cwd_and_selected_environment() {
    let fixture = Fixture::new();
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
    let id = fixture.active();
    let root = fixture.generation(&id);
    let launched = parse(&success({
        let mut command = fixture.cmd(TL, &["parent", "two words", "--generation", "--", "日本語"]);
        command
            .env("PYTHONPATH", "from-caller")
            .env("PYTHONHOME", "/does/not/exist")
            .env("TL_RUNTIME_ROOT", &fixture.caller)
            .env("TL_REPO_ROOT", &fixture.caller)
            .env("TL_RUNTIME_GENERATION", "stale")
            .env("TL_RUNTIME_GENERATION_FD", "stale")
            .env("TL_RUNTIME_SOURCE_SHA", "stale");
        command
    }));
    assert_eq!(
        launched["argv"],
        json!(["two words", "--generation", "--", "日本語"])
    );
    assert_eq!(launched["cwd"], text(&fixture.caller));
    assert_eq!(launched["version"], "first");
    assert_eq!(launched["safe_path"], true);
    assert_eq!(launched["env"]["TL_RUNTIME_GENERATION"], id);
    assert!(
        launched["env"]["TL_RUNTIME_GENERATION_FD"]
            .as_str()
            .unwrap()
            .parse::<i32>()
            .unwrap()
            >= 3
    );
    assert_eq!(
        launched["env"]["TL_RUNTIME_SOURCE_SHA"],
        fixture.original_sha
    );
    assert_eq!(launched["env"]["TL_RUNTIME_ROOT"], text(&root));
    assert_eq!(launched["env"]["TL_REPO_ROOT"], text(&fixture.repo));
    assert_eq!(launched["env"]["TL_RUNTIME_HOME"], text(&fixture.home));
    assert_eq!(
        launched["env"]["PYTHONPATH"],
        format!("{}/.agents/ops:{}", root.display(), root.display())
    );
    assert_eq!(
        launched["env"]["TL_RUNTIME_CALLER_PYTHONPATH"],
        "from-caller"
    );
    assert_eq!(launched["env"]["PYTHONHOME"], Value::Null);
    assert!(
        launched["env"]["TL_RUNTIME_LAUNCH_NS"]
            .as_str()
            .unwrap()
            .parse::<u64>()
            .unwrap()
            > 0
    );
    // The launch belongs to the exec'd process: it keeps the Launcher's PID.
    assert_eq!(
        launched["env"]["TL_RUNTIME_LAUNCH_PID"],
        launched["pid"].to_string()
    );
    assert!(launched["locks"].as_array().unwrap().iter().all(|link| {
        link.as_str()
            .is_none_or(|link| !link.ends_with("/locks/gc.lock"))
    }));

    fixture.publish("second", 0);
    fixture.runtime(&["update"]);
    assert_eq!(fixture.launch(&["parent"])["version"], "second");
    let detached = parse(&success({
        let mut command = fixture.cmd(TL, &["--generation", &id, "parent"]);
        command.env_remove("TL_RUNTIME_GENERATION_FD");
        command
    }));
    assert_eq!(detached["version"], "first");
    assert!(detached["env"]["TL_RUNTIME_GENERATION_FD"].is_string());

    let worktree = fixture.base().join("explicit developer checkout");
    write_source(&worktree, "dev", 0);
    let dev = parse(&success({
        let mut command = fixture.cmd(TL, &["--dev", text(&worktree), "parent", "--arg"]);
        command
            .env("TL_RUNTIME_GENERATION", &id)
            .env("TL_RUNTIME_GENERATION_FD", "stale")
            .env("TL_RUNTIME_SOURCE_SHA", &fixture.original_sha)
            .env("TL_RUNTIME_CALLER_PYTHONPATH", "stale");
        command
    }));
    assert_eq!(dev["version"], "dev");
    assert_eq!(dev["env"]["TL_RUNTIME_ROOT"], text(&worktree));
    assert_eq!(dev["env"]["TL_RUNTIME_GENERATION"], Value::Null);
    assert_eq!(dev["env"]["TL_RUNTIME_GENERATION_FD"], Value::Null);
    assert_eq!(dev["env"]["TL_RUNTIME_SOURCE_SHA"], Value::Null);
    assert_eq!(dev["env"]["TL_RUNTIME_CALLER_PYTHONPATH"], Value::Null);
    assert_eq!(dev["env"]["TL_RUNTIME_LAUNCH_PID"], dev["pid"].to_string());
    assert_eq!(dev["cwd"], text(&fixture.caller));
    assert_eq!(dev["argv"], json!(["--arg"]));
}

#[test]
fn launcher_refuses_invalid_inputs_with_one_json_line_and_exit_78() {
    let fixture = Fixture::new();
    let failure = |args: &[&str], code: &str| {
        assert_launch_failure(&output(fixture.cmd(TL, args)), code);
    };
    let config = fixture.home.join("config.json");
    let original = fs::read(&config).unwrap();
    fs::remove_file(&config).unwrap();
    failure(&["parent"], "config_missing");
    fs::write(&config, b"garbage").unwrap();
    failure(&["parent"], "config_missing");
    fs::write(&config, original).unwrap();

    failure(&["parent"], "no_active_generation");
    symlink("/old-worktree", fixture.home.join("active")).unwrap();
    failure(&["parent"], "active_generation_invalid");
    fs::remove_file(fixture.home.join("active")).unwrap();
    symlink(
        "generations/000001-000000000000",
        fixture.home.join("active"),
    )
    .unwrap();
    failure(&["parent"], "active_generation_invalid");
    fs::remove_file(fixture.home.join("active")).unwrap();

    fixture.runtime(&["update"]);
    let id = fixture.active();
    let manifest_path = fixture.generation(&id).join(".tl-generation.json");
    let original = fixture.manifest(&id);
    fs::set_permissions(&manifest_path, fs::Permissions::from_mode(0o600)).unwrap();
    let mut changed = original.clone();
    changed["launch_protocol"] = json!(2);
    fs::write(&manifest_path, changed.to_string()).unwrap();
    failure(&["parent"], "launch_protocol_mismatch");
    changed = original.clone();
    changed["verification"]["status"] = json!("held");
    fs::write(&manifest_path, changed.to_string()).unwrap();
    failure(
        &["--generation", &id, "parent"],
        "active_generation_invalid",
    );
    changed = original.clone();
    changed["id"] = json!("000001-001122334455");
    fs::write(&manifest_path, changed.to_string()).unwrap();
    failure(&["parent"], "active_generation_invalid");
    fs::write(&manifest_path, original.to_string()).unwrap();

    failure(&["unknown"], "entry_missing");
    let entries_path = fixture
        .generation(&id)
        .join(".agents/ops/runtime/entries.json");
    let original = fs::read(&entries_path).unwrap();
    fs::set_permissions(&entries_path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(
        &entries_path,
        r#"{"schema_version":1,"entries":{"parent":{"module":"../outside"}}}"#,
    )
    .unwrap();
    failure(&["parent"], "entry_missing");
    fs::write(&entries_path, original).unwrap();

    let mut altered = read(&config);
    let invalid_python = fixture.base().join("invalid-python");
    write_executable(&invalid_python, "echo unexpected-shell-fallback");
    altered["python"] = json!(invalid_python);
    fs::write(&config, altered.to_string()).unwrap();
    failure(&["parent"], "exec_failed");
}

fn assert_launch_failure(result: &Output, code: &str) -> Value {
    assert_eq!(result.status.code(), Some(78), "{result:?}");
    assert!(result.stdout.is_empty(), "{result:?}");
    let error = std::str::from_utf8(&result.stderr).unwrap();
    assert_eq!(error.lines().count(), 1, "{error}");
    let record: Value = serde_json::from_str(error).unwrap();
    assert_eq!(record["error"], "tl_launch_failed");
    assert_eq!(record["code"], code, "{record}");
    assert!(!record["detail"].as_str().unwrap().is_empty());
    record
}

#[test]
fn launcher_rejects_modules_absent_from_selected_tree() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let root = fixture.generation(&fixture.active());
    let entries = root.join(".agents/ops/runtime/entries.json");
    fs::set_permissions(&entries, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(
        &entries,
        r#"{"schema_version":1,"entries":{
        "missing":{"module":"fixture_module_does_not_exist"},"external":{"module":"this"}
    }}"#,
    )
    .unwrap();
    let missing = output(fixture.cmd(TL, &["missing"]));
    let external = output(fixture.cmd(TL, &["external"]));
    assert_eq!(
        [missing.status.code(), external.status.code()],
        [Some(78), Some(78)]
    );
    assert_launch_failure(&missing, "entry_missing");
    assert_launch_failure(&external, "entry_missing");

    let dev = fixture.base().join("dev");
    write_source(&dev, "dev", 0);
    write(&fixture.caller, "external.py", "print('outside tree')");
    symlink(
        fixture.caller.join("external.py"),
        dev.join(".agents/ops/external.py"),
    )
    .unwrap();
    write(
        &dev,
        ".agents/ops/runtime/entries.json",
        r#"{"schema_version":1,"entries":{
        "external-link":{"module":"external"},"pkg":{"module":"pkg"},"shadowed":{"module":"pkg.missing"}
    }}"#,
    );
    write(&dev, ".agents/ops/pkg/__init__.py", "");
    write(
        &dev,
        ".agents/ops/pkg/__main__.py",
        "print('package entry')\n",
    );
    write(&dev, "pkg/__init__.py", "");
    write(
        &dev,
        "pkg/missing.py",
        "print('shadowed by earlier package')\n",
    );
    for entry in ["external-link", "shadowed"] {
        assert_launch_failure(
            &output(fixture.cmd(TL, &["--dev", text(&dev), entry])),
            "entry_missing",
        );
    }
    assert_eq!(
        success(fixture.cmd(TL, &["--dev", text(&dev), "pkg"])).stdout,
        b"package entry\n"
    );
}

#[test]
fn supervisor_rejects_verifier_absent_from_selected_tree() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let active = fixture.active();
    fs::remove_file(fixture.publisher.join(".agents/ops/runtime/verify.py")).unwrap();
    fs::remove_file(fixture.publisher.join(".agents/ops/runtime/__init__.py")).unwrap();
    commit(&fixture.publisher);

    // Model a shared Python installation with an additional installed search path.
    // The bytecode precompile also runs this Python; only verifier starts count.
    let wrapper = fixture.base().join("python-wrapper");
    write_executable(
        &wrapper,
        &format!(
            "#!/bin/sh\ncase \"$*\" in *runtime.verify*) printf 'started\\n' >> \"$TL_RUNTIME_HOME/verify-wrapper-calls\";; esac\nexport PYTHONPATH=\"$PYTHONPATH:$TEST_EXTERNAL_PYTHON\"\nexec '{}' \"$@\"\n",
            fixture.python.display()
        ),
    );
    let config_path = fixture.home.join("config.json");
    let mut config = read(&config_path);
    config["python"] = json!(wrapper);
    fs::write(config_path, config.to_string()).unwrap();
    let external = fixture.base().join("external-python");
    let update = || {
        let mut command = fixture.cmd(SUPERVISOR, &["update"]);
        command.env("TEST_EXTERNAL_PYTHON", &external);
        output(command)
    };
    let missing = update();
    write(&external, "runtime/__init__.py", "");
    write(
        &external,
        "runtime/verify.py",
        r#"print('{"checks":{"outside":true}}')"#,
    );
    fixture.publish("missing verifier with external match", 0);
    let installed = update();
    assert_eq!(
        [missing.status.code(), installed.status.code()],
        [Some(1), Some(1)]
    );
    for result in [&missing, &installed] {
        let cycle = parse(result);
        assert_eq!(cycle["outcome"], "rejected");
        assert_eq!(cycle["candidate_state"], "rejected");
        assert!(
            cycle["pending"]["detail"]
                .as_str()
                .unwrap()
                .contains("runtime.verify")
        );
    }
    assert!(!fixture.home.join("verify-wrapper-calls").exists());
    assert_eq!(fixture.active(), active);
}

#[test]
fn native_declaration_only_change_is_not_equivalent() {
    let fixture = Fixture::new();
    add_native(&fixture.publisher);
    let mut spec = read(
        &fixture
            .publisher
            .join(".agents/ops/runtime/generation.json"),
    );
    spec["paths"] = json!([
        ".agents/ops/runtime/entries.json",
        ".agents/ops/runtime/__init__.py",
        ".agents/ops/runtime/verify.py",
        ".agents/ops/demo.py",
        ".agents/ops/verify-exit",
        ".agents/ops/version",
        "component"
    ]);
    let mut initial = spec.clone();
    initial.as_object_mut().unwrap().remove("native");
    let commit_spec = |value: &Value| {
        write(
            &fixture.publisher,
            ".agents/ops/runtime/generation.json",
            &value.to_string(),
        );
        commit(&fixture.publisher);
    };
    commit_spec(&initial);
    fixture.runtime(&["update"]);
    let first = fixture.active();
    let first_manifest = fixture.manifest(&first);
    assert!(first_manifest.get("native").is_none());
    assert!(
        !fixture
            .generation(&first)
            .join(".agents/ops/runtime/generation.json")
            .exists()
    );

    commit_spec(&spec);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
    let native = fixture.active();
    assert_ne!(native, first);
    let manifest = fixture.manifest(&native);
    assert_eq!(manifest["tree_ids"], first_manifest["tree_ids"]);
    assert_ne!(manifest["spec_sha256"], first_manifest["spec_sha256"]);
    assert!(
        manifest["native"]["stub-native"]["sha256"]
            .as_str()
            .is_some()
    );
    assert_eq!(
        success(Command::new(
            fixture.generation(&native).join(".native/bin/stub-native")
        ))
        .stdout,
        b"from native\n"
    );

    spec["paths"].as_array_mut().unwrap().reverse();
    spec["native"]["workspace"] = json!("component/");
    commit_spec(&spec);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "equivalent");
    assert_eq!(fixture.active(), native);
}

#[test]
fn verifies_new_candidates_rechecks_holds_and_compares_tree_ids() {
    let fixture = Fixture::new();
    let first = fixture.runtime(&["update"]);
    let first_id = fixture.active();
    assert_eq!(first["detected_sha"], fixture.original_sha);
    assert_eq!(first["local_main_sha"], fixture.original_sha);
    assert_eq!(first["candidate_state"], "active");
    let root = fixture.generation(&first_id);
    assert!(!root.join(".git").exists());
    assert_eq!(fs::metadata(&root).unwrap().mode() & 0o222, 0);
    assert_eq!(
        fs::metadata(root.join(".agents/ops/demo.py"))
            .unwrap()
            .mode()
            & 0o222,
        0
    );
    assert_eq!(
        fixture.manifest(&first_id)["verification"]["checks"]["version"],
        "first"
    );

    write(&fixture.repo, ".agents/ops/version", "local dirty edit");
    let rejected_sha = fixture.publish("broken", 1);
    let rejected_result = output(fixture.cmd(SUPERVISOR, &["update"]));
    assert_eq!(rejected_result.status.code(), Some(1));
    let rejected = parse(&rejected_result);
    assert_eq!(rejected["outcome"], "rejected");
    assert_eq!(rejected["pending"]["reason"], "verification_failed");
    assert_eq!(rejected["detected_sha"], rejected_sha);
    assert_eq!(fixture.active(), first_id);
    assert_eq!(fixture.verify_count(), 2);
    assert_eq!(
        parse(&output(fixture.cmd(SUPERVISOR, &["update", "--recheck"])))["outcome"],
        "rejected"
    );
    assert_eq!(fixture.verify_count(), 2);
    assert_eq!(
        read(&fixture.home.join("status.json"))["outcome"],
        "rejected"
    );

    let held_sha = fixture.publish("needs state", 3);
    let held = fixture.runtime(&["update"]);
    let held_id = held["candidate_id"].as_str().unwrap();
    assert_eq!(held["candidate_state"], "held");
    assert_eq!(held["pending"]["reason"], "state_incompatible");
    assert_eq!(held["detected_sha"], held_sha);
    assert_eq!(fixture.active(), first_id);
    assert_eq!(fixture.verify_count(), 3);
    assert_eq!(
        fixture.runtime(&["update"])["pending"]["reason"],
        "state_incompatible"
    );
    assert_eq!(fixture.verify_count(), 3);

    write(&fixture.home, "verify-exit", "4");
    let held = fixture.runtime(&["update", "--recheck"]);
    assert_eq!(held["pending"]["reason"], "dependency_mismatch");
    assert_eq!(held["pending"]["detail"], "fixture verify mode 4");
    assert_eq!(held["candidate_id"], held_id);
    assert_eq!(fixture.active(), first_id);
    assert_eq!(fixture.verify_count(), 4);

    write(&fixture.home, "verify-exit", "0");
    let index_path = fixture.home.join("index.json");
    let mut index = read(&index_path);
    index["generations"][held_id]["checked_at"] = json!(1);
    fs::write(index_path, index.to_string()).unwrap();
    let activated = fixture.runtime(&["update"]);
    assert_eq!(activated["outcome"], "activated");
    assert_eq!(fixture.active(), held_id);
    assert_eq!(fixture.verify_count(), 5);
    assert_eq!(
        fixture.manifest(held_id)["verification"]["status"],
        "passed"
    );

    write(&fixture.publisher, "unrelated.txt", "not in paths");
    let equivalent_sha = commit(&fixture.publisher);
    let equivalent = fixture.runtime(&["update"]);
    assert_eq!(equivalent["outcome"], "equivalent");
    assert_eq!(equivalent["detected_sha"], equivalent_sha);
    assert_eq!(equivalent["local_main_sha"], fixture.original_sha);
    assert_eq!(fixture.active(), held_id);
    assert_eq!(fixture.verify_count(), 5);
    assert_eq!(
        git(&fixture.repo, ["rev-parse", "HEAD"]),
        fixture.original_sha
    );
    assert_eq!(
        git(&fixture.repo, ["rev-parse", "refs/remotes/origin/main"]),
        fixture.original_sha
    );
    assert_eq!(
        git(
            &fixture.repo,
            ["rev-parse", "refs/tennis-lab/runtime/candidate"]
        ),
        equivalent_sha
    );
    assert_eq!(
        fs::read_to_string(fixture.repo.join(".agents/ops/version")).unwrap(),
        "local dirty edit"
    );
}

#[test]
fn registry_lock_busy_retries_the_same_candidate_on_the_next_update() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let active = fixture.active();
    let candidate_sha = fixture.publish("writer holds registry", 75);

    let held = fixture.runtime(&["update"]);
    let id = held["candidate_id"].as_str().unwrap();
    assert_eq!(held["detected_sha"], candidate_sha);
    assert_eq!(held["outcome"], "held");
    assert_eq!(held["candidate_state"], "held");
    assert_eq!(held["pending"]["reason"], "registry_lock_busy");
    assert_eq!(fixture.active(), active);
    assert_eq!(fixture.verify_count(), 2);
    assert_eq!(
        fixture.manifest(id)["verification"]["reason"],
        "registry_lock_busy"
    );

    write(&fixture.home, "verify-exit", "0");
    let retry = fixture.runtime(&["update"]);
    assert_eq!(retry["outcome"], "activated");
    assert_eq!(retry["candidate_id"], id);
    assert_eq!(fixture.active(), id);
    assert_eq!(fixture.verify_count(), 3);
}

#[test]
fn update_contention_leaves_the_previous_cycle_and_active_untouched() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let active = fixture.active();
    let previous = fs::read(fixture.home.join("status.json")).unwrap();
    let guard = File::open(fixture.home.join("locks/update.lock")).unwrap();
    guard.lock().unwrap();
    fixture.publish("incoming", 0);
    let busy = success(fixture.cmd(SUPERVISOR, &["update"]));
    assert!(busy.stdout.is_empty() && busy.stderr.is_empty());
    assert_eq!(fixture.active(), active);
    assert_eq!(
        fs::read(fixture.home.join("status.json")).unwrap(),
        previous
    );
    drop(guard);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
}

#[test]
fn native_artifacts_build_offline_reuse_the_workspace_tree_and_reject_bad_builds() {
    let fixture = Fixture::new();
    let wrapper = fixture.base().join("record-cargo");
    write_executable(
        &wrapper,
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$TL_RUNTIME_HOME/cargo-calls\"\nexec '{}' \"$@\"\n",
            env!("CARGO")
        ),
    );
    fs::remove_file(fixture.home.join("config.json")).unwrap();
    fixture.init(&wrapper);
    add_native(&fixture.publisher);
    commit(&fixture.publisher);
    fixture.runtime(&["update"]);
    let first = fixture.active();
    let executable = fixture.generation(&first).join(".native/bin/stub-native");
    assert_eq!(success(Command::new(&executable)).stdout, b"from native\n");
    let independent_sha = String::from_utf8(
        success({
            let mut command = Command::new("sha256sum");
            command.arg(&executable);
            command
        })
        .stdout,
    )
    .unwrap();
    assert_eq!(
        fixture.manifest(&first)["native"]["stub-native"]["sha256"],
        independent_sha.split_whitespace().next().unwrap()
    );
    let calls = fixture.home.join("cargo-calls");
    let first_call = fs::read_to_string(&calls).unwrap();
    assert!(first_call.starts_with("build --release --locked --offline "));

    fixture.publish("new Python, same native workspace", 0);
    fixture.runtime(&["update"]);
    let second = fixture.active();
    assert_ne!(first, second);
    assert_eq!(
        fixture.manifest(&first)["native"],
        fixture.manifest(&second)["native"]
    );
    assert_eq!(fs::read_to_string(&calls).unwrap(), first_call);
    let tree = git(&fixture.publisher, ["rev-parse", "HEAD:component"]);
    assert!(
        fixture
            .home
            .join("native-cache")
            .join(tree)
            .join("stub-native")
            .is_file()
    );

    write(&fixture.publisher, "component/src/main.rs", "broken rust");
    commit(&fixture.publisher);
    let failed = output(fixture.cmd(SUPERVISOR, &["update"]));
    assert_eq!(failed.status.code(), Some(1));
    let failed = parse(&failed);
    assert_eq!(failed["outcome"], "rejected");
    assert_eq!(failed["pending"]["reason"], "prepare_failed");
    assert!(
        failed["pending"]["detail"]
            .as_str()
            .unwrap()
            .contains("native cargo build")
    );
    assert_eq!(fixture.active(), second);
    assert_eq!(fs::read_to_string(calls).unwrap().lines().count(), 2);
}

#[test]
fn generations_ship_unchecked_hash_bytecode_and_reject_uncompilable_sources() {
    let fixture = Fixture::new();
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
    let first = fixture.active();
    let source = fixture.generation(&first).join(".agents/ops/demo.py");
    // Ask the configured Python which file a level-0 import of the module reads.
    let cached = success({
        let mut command = Command::new(&fixture.python);
        command.args([
            "-I",
            "-c",
            "import importlib.util, sys; print(importlib.util.cache_from_source(sys.argv[1]))",
            text(&source),
        ]);
        command
    })
    .stdout;
    let pyc = std::path::PathBuf::from(String::from_utf8(cached).unwrap().trim());
    let header = fs::read(&pyc).unwrap();
    // PEP 552 flags: bit 0 hash-based, bit 1 check_source.
    assert_eq!(u32::from_le_bytes(header[4..8].try_into().unwrap()), 0b01);
    assert_eq!(fs::metadata(&pyc).unwrap().permissions().mode() & 0o222, 0);
    assert_eq!(
        fs::metadata(pyc.parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o222,
        0
    );
    assert_eq!(fixture.launch(&["parent"])["version"], "first");

    write(
        &fixture.publisher,
        ".agents/ops/broken.py",
        "def broken(:\n",
    );
    commit(&fixture.publisher);
    let failed = output(fixture.cmd(SUPERVISOR, &["update"]));
    assert_eq!(failed.status.code(), Some(1));
    let failed = parse(&failed);
    assert_eq!(failed["outcome"], "rejected");
    assert_eq!(failed["pending"]["reason"], "prepare_failed");
    let detail = failed["pending"]["detail"].as_str().unwrap();
    assert!(detail.contains("compile bytecode") && detail.contains("broken.py"));
    assert_eq!(fixture.active(), first);
}

#[test]
fn a_generation_from_an_older_preparation_is_prepared_again_for_the_same_source() {
    let fixture = Fixture::new();
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
    let first = fixture.active();
    let manifest = fixture.manifest(&first);
    assert_eq!(manifest["preparation"], 1);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "unchanged");

    // A Supervisor without the bytecode step wrote no preparation level.
    let path = fixture.generation(&first).join(".tl-generation.json");
    let mut older = manifest.clone();
    older.as_object_mut().unwrap().remove("preparation");
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&path, older.to_string()).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).unwrap();
    assert_eq!(fixture.launch(&["parent"])["version"], "first");

    let rebuilt = fixture.runtime(&["update"]);
    assert_eq!(rebuilt["outcome"], "activated");
    let second = fixture.active();
    assert_ne!(second, first);
    let again = fixture.manifest(&second);
    assert_eq!(again["source_sha"], manifest["source_sha"]);
    assert_eq!(again["preparation"], 1);
    let cached = fixture.generation(&second).join(".agents/ops/__pycache__");
    assert!(fs::read_dir(&cached).unwrap().any(|entry| {
        entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("demo.")
    }));
    assert_eq!(fixture.launch(&["parent"])["version"], "first");
    assert_eq!(fixture.runtime(&["update"])["outcome"], "unchanged");
}

#[test]
fn supervisor_enforces_verifier_success_contract_and_accepts_legacy_pin() {
    let fixture = Fixture::new();
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
    let legacy = fixture.active();
    let mut holder = HeldProcess::start(&mut fixture.cmd(TL, &["parent", "--hold"]));
    holder.line();
    write(
        &fixture.publisher,
        ".agents/ops/runtime/entries.json",
        r#"{"schema_version":1,"board_migration_protocol":1,"entries":{"parent":{"module":"demo"}}}"#,
    );
    write(
        &fixture.publisher,
        ".agents/ops/runtime/verify.py",
        r#"
import json
import os
from pathlib import Path
import sys

assert sys.argv[1:4] == ["--json", "--board-migration-protocol", "1"]
if len(sys.argv) == 5:
    assert sys.argv[4] == "--migrate-board"
    (Path(os.environ["TL_RUNTIME_HOME"]) / "live-check").touch()
    print(json.dumps({"schema_version": 1, "status": "passed", "reason": "passed",
                      "checks": {"board_migration": "passed"}}))
else:
    print(Path(".agents/ops/verify-response.json").read_text())
"#,
    );
    let good = json!({"schema_version": 1, "status": "passed", "reason": "passed",
                     "checks": {"board_migration_required": false}});
    let response = |value: &Value| {
        write(
            &fixture.publisher,
            ".agents/ops/verify-response.json",
            &value.to_string(),
        );
        commit(&fixture.publisher);
    };
    for (field, value) in [
        ("schema_version", json!(2)),
        ("status", json!("failed")),
        ("reason", json!("state_incompatible")),
        ("checks", json!({})),
        ("checks", json!({"board_migration_required": "false"})),
    ] {
        let mut invalid = good.clone();
        invalid[field] = value;
        response(&invalid);
        let result = output(fixture.cmd(SUPERVISOR, &["update"]));
        assert_eq!(result.status.code(), Some(1));
        assert_eq!(
            parse(&result)["pending"]["reason"],
            "verification_failed",
            "{invalid}"
        );
        assert_eq!(fixture.active(), legacy);
        assert!(!fixture.home.join("live-check").exists());
    }
    response(&good);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
    assert!(fixture.home.join("live-check").exists());
    success(fixture.cmd(SUPERVISOR, &["pin", &legacy]));
    assert_eq!(fixture.active(), legacy);
    holder.finish();
}

#[test]
fn pin_disable_enable_repair_and_doctor_preserve_active_authority() {
    let fixture = Fixture::new();
    assert_eq!(
        output(fixture.cmd(SUPERVISOR, &["doctor"])).status.code(),
        Some(1)
    );
    fixture.runtime(&["update"]);
    let first = fixture.active();
    fixture.publish("later", 0);
    fixture.runtime(&["update"]);
    let later = fixture.active();
    assert_eq!(fixture.runtime(&["doctor"])["healthy"], true);

    write(&fixture.home, "verify-exit", "3");
    assert_eq!(
        output(fixture.cmd(SUPERVISOR, &["pin", &first]))
            .status
            .code(),
        Some(1)
    );
    assert_eq!(fixture.active(), later);
    write(&fixture.home, "verify-exit", "0");
    success(fixture.cmd(SUPERVISOR, &["pin", &first]));
    assert_eq!(fixture.active(), first);
    assert_eq!(fixture.runtime(&["update"])["pending"]["reason"], "pinned");
    assert_eq!(fixture.runtime(&["status"])["pin"], first);

    success(fixture.cmd(SUPERVISOR, &["disable"]));
    success(fixture.cmd(SUPERVISOR, &["disable"]));
    let launch_error = output(fixture.cmd(TL, &["parent"]));
    assert_eq!(launch_error.status.code(), Some(78));
    assert_eq!(
        serde_json::from_slice::<Value>(&launch_error.stderr).unwrap()["code"],
        "no_active_generation"
    );
    assert!(!fixture.home.join("index.json").exists());
    assert!(fixture.home.join("index.disabled.json").is_file());
    assert_eq!(fixture.runtime(&["status"])["parked"]["id"], first);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "disabled");
    fixture.runtime(&["gc"]);
    write(&fixture.home, "verify-exit", "3");
    assert_eq!(
        output(fixture.cmd(SUPERVISOR, &["enable"])).status.code(),
        Some(1)
    );
    assert!(!fixture.home.join("active").exists());
    assert!(fixture.home.join("index.disabled.json").is_file());
    write(&fixture.home, "verify-exit", "0");
    success(fixture.cmd(SUPERVISOR, &["enable"]));
    success(fixture.cmd(SUPERVISOR, &["enable"]));
    assert_eq!(fixture.active(), first);

    fs::write(fixture.home.join("index.json"), "corrupt").unwrap();
    assert_eq!(fixture.launch(&["parent"])["version"], "first");
    assert_eq!(fixture.runtime(&["status"])["active"]["id"], first);
    assert_eq!(
        output(fixture.cmd(SUPERVISOR, &["doctor"])).status.code(),
        Some(1)
    );
    assert_eq!(fixture.runtime(&["repair"])["index_rebuilt"], true);
    let status = fixture.runtime(&["status"]);
    assert_eq!(status["index"]["generations"][&first]["state"], "active");
    assert_eq!(status["index"]["generations"][&later]["state"], "retired");
    success(fixture.cmd(SUPERVISOR, &["pin", "--clear"]));
    assert_eq!(fixture.runtime(&["status"])["pin"], Value::Null);
    fixture.runtime(&["update"]);
    assert_eq!(fixture.launch(&["parent"])["version"], "later");
    let verified = fixture.active();
    fs::remove_file(fixture.home.join("active")).unwrap();
    let missing = output(fixture.cmd(SUPERVISOR, &["update"]));
    assert_eq!(missing.status.code(), Some(1));
    assert_eq!(parse(&missing)["outcome"], "failed");
    assert!(!fixture.home.join("active").exists());
    success(fixture.cmd(SUPERVISOR, &["pin", &verified]));
    assert_eq!(fixture.active(), verified);
}

#[test]
fn enable_can_select_a_compatible_generation_when_parked_is_incompatible() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let compatible = fixture.active();
    fixture.publish("subsequently incompatible", 0);
    fixture.runtime(&["update"]);
    let parked = fixture.active();
    success(fixture.cmd(SUPERVISOR, &["pin", &parked]));
    success(fixture.cmd(SUPERVISOR, &["disable"]));
    write(&fixture.home, &format!("verify-exit-{parked}"), "3");

    let result = output(fixture.cmd(SUPERVISOR, &["enable"]));
    assert_eq!(result.status.code(), Some(1));
    assert!(!fixture.home.join("active").exists());
    assert_eq!(fixture.runtime(&["status"])["parked"]["id"], parked);

    success(fixture.cmd(SUPERVISOR, &["enable", "--generation", &compatible]));
    assert_eq!(fixture.active(), compatible);
    let status = fixture.runtime(&["status"]);
    assert_eq!(status["parked"], Value::Null);
    assert_eq!(status["pin"], Value::Null);
    assert_eq!(status["disabled"], false);
    assert_eq!(fixture.launch(&["parent"])["version"], "first");
    assert!(fixture.home.join("index.json").is_file());
    assert!(!fixture.home.join("index.disabled.json").exists());
}

fn missing_active_remains_a_fault_after(maintenance: &str) {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let id = fixture.active();
    fs::remove_file(fixture.home.join("active")).unwrap();
    fixture.runtime(&[maintenance]);
    let result = output(fixture.cmd(SUPERVISOR, &["update"]));
    assert_eq!(
        result.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    assert_eq!(parse(&result)["outcome"], "failed");
    assert!(!fixture.home.join("active").exists());
    let result = output(fixture.cmd(SUPERVISOR, &["update", "--recheck"]));
    assert_eq!(result.status.code(), Some(1));
    assert!(!fixture.home.join("active").exists());
    assert_eq!(fixture.verify_count(), 1);

    success(fixture.cmd(SUPERVISOR, &["pin", &id]));
    assert_eq!(fixture.active(), id);
    assert_eq!(fixture.runtime(&["update"])["outcome"], "pinned");
}

#[test]
fn missing_active_remains_a_fault_after_repair() {
    missing_active_remains_a_fault_after("repair");
}

#[test]
fn missing_active_remains_a_fault_after_gc() {
    missing_active_remains_a_fault_after("gc");
}

#[test]
fn install_switches_versioned_binaries_and_only_links_units() {
    let fixture = Fixture::new();
    let binaries = fixture.base().join("release");
    fs::create_dir(&binaries).unwrap();
    write_executable(&binaries.join("tl"), "#!/bin/sh\necho initial-launcher\n");
    write_executable(
        &binaries.join("tl-runtime"),
        "#!/bin/sh\necho initial-supervisor\n",
    );
    let links = fixture.base().join("public-bin");
    let args = [
        "install",
        "--from",
        text(&binaries),
        "--link-dir",
        text(&links),
        "--version",
        "before",
    ];
    fixture.runtime(&args);
    let bin = fixture.home.join("bin");
    let saved = bin.join("versions/before");
    let before = saved.join("tl");
    let inode = fs::metadata(&before).unwrap().ino();
    assert_eq!(
        fs::read_link(bin.join("tl")).unwrap(),
        std::path::Path::new("versions/before/tl")
    );
    assert_eq!(
        fs::read_link(bin.join("tl-runtime")).unwrap(),
        std::path::Path::new("versions/before/tl-runtime")
    );
    assert_eq!(fs::read_link(links.join("tl")).unwrap(), bin.join("tl"));
    fixture.runtime(&args);
    assert_eq!(fs::metadata(&before).unwrap().ino(), inode);

    let replacement = fixture.base().join("replacement");
    fs::create_dir(&replacement).unwrap();
    write_executable(&replacement.join("tl"), "#!/bin/sh\necho replacement\n");
    write_executable(
        &replacement.join("tl-runtime"),
        "#!/bin/sh\necho replacement-supervisor\n",
    );
    let collision = output(fixture.cmd(
        SUPERVISOR,
        &[
            "install",
            "--from",
            text(&replacement),
            "--version",
            "before",
        ],
    ));
    assert_eq!(collision.status.code(), Some(1));
    assert_eq!(fs::metadata(&before).unwrap().ino(), inode);
    fixture.runtime(&[
        "install",
        "--from",
        text(&replacement),
        "--version",
        "after",
    ]);
    assert_eq!(
        success(Command::new(links.join("tl"))).stdout,
        b"replacement\n"
    );
    assert_eq!(fs::metadata(&before).unwrap().ino(), inode);
    // A saved version directory is itself an install source: roll back to it.
    let restored = fixture.runtime(&["install", "--from", text(&saved)]);
    assert_eq!(
        success(Command::new(links.join("tl"))).stdout,
        b"initial-launcher\n"
    );
    assert_eq!(
        success(Command::new(bin.join("tl-runtime"))).stdout,
        b"initial-supervisor\n"
    );
    assert!(
        bin.join("versions")
            .join(restored["version"].as_str().unwrap())
            .is_dir()
    );

    write(
        &fixture.repo,
        ".agents/ops/install_units.sh",
        include_str!("../../../install_units.sh"),
    );
    write(
        &fixture.repo,
        ".agents/ops/native/systemd/tennis-lab-runtime-update.service",
        include_str!("../../systemd/tennis-lab-runtime-update.service"),
    );
    write(
        &fixture.repo,
        ".agents/ops/native/systemd/tennis-lab-runtime-update.timer",
        include_str!("../../systemd/tennis-lab-runtime-update.timer"),
    );
    write_executable(
        &links.join("systemctl"),
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$TL_RUNTIME_HOME/systemctl-calls\"\n",
    );
    let config = fixture.base().join("xdg-config");
    success({
        let mut command = fixture.cmd(SUPERVISOR, &["install", "--units"]);
        command.env("XDG_CONFIG_HOME", &config).env(
            "PATH",
            std::env::join_paths(
                std::iter::once(links)
                    .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
            )
            .unwrap(),
        );
        command
    });
    for suffix in ["service", "timer"] {
        let name = format!("tennis-lab-runtime-update.{suffix}");
        assert_eq!(
            fs::read_link(config.join("systemd/user").join(&name)).unwrap(),
            fixture.repo.join(".agents/ops/native/systemd").join(name)
        );
    }
    assert_eq!(
        fs::read_to_string(fixture.home.join("systemctl-calls")).unwrap(),
        "--user daemon-reload\n"
    );
}

#[test]
fn gc_protects_active_newest_two_and_readable_proc_references() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let first = fixture.active();
    let process_args = ["-c", "print('ready', flush=True); input()"];
    let mut by_environment = HeldProcess::start(
        fixture
            .cmd(text(&fixture.python), &process_args)
            .env("TL_RUNTIME_GENERATION", &first),
    );
    assert_eq!(by_environment.line(), "ready");
    fixture.publish("cwd", 0);
    fixture.runtime(&["update"]);
    let cwd_id = fixture.active();
    let mut by_cwd = HeldProcess::start(
        fixture
            .cmd(text(&fixture.python), &process_args)
            .env_remove("TL_RUNTIME_GENERATION")
            .current_dir(fixture.generation(&cwd_id).join(".agents")),
    );
    assert_eq!(by_cwd.line(), "ready");
    fixture.publish("retained", 0);
    fixture.runtime(&["update"]);
    let previous = fixture.active();
    fixture.publish("newest", 0);
    fixture.runtime(&["update"]);
    let latest = fixture.active();

    // Both older generations were eligible during the update but had separate /proc references.
    assert!(fixture.generation(&first).exists());
    assert!(fixture.generation(&cwd_id).exists());
    success(fixture.cmd(SUPERVISOR, &["pin", &first]));
    by_environment.finish();
    by_cwd.finish();
    let gc = fixture.runtime(&["gc"]);
    assert_eq!(gc["removed"], json!([cwd_id]));
    assert!(fixture.generation(&first).exists());
    assert!(fixture.generation(&previous).exists());
    assert!(fixture.generation(&latest).exists());
    assert!(!fixture.generation(&cwd_id).exists());
    assert_eq!(
        fixture.runtime(&["status"])["index"]["generations"][&cwd_id]["state"],
        "removed"
    );
}

fn until<T>(mut value: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(value) = value() {
            return value;
        }
        assert!(
            Instant::now() < deadline,
            "timed out synchronizing processes"
        );
        std::thread::yield_now();
    }
}

#[test]
fn auxiliary_launcher_inherits_the_guard_while_waiting_for_gc() {
    let fixture = Fixture::new();
    let helper = r#"
import os
from pathlib import Path
import subprocess
import sys

tl, preload, base, runtime_home = sys.argv[1:]
generation = os.environ["TL_RUNTIME_GENERATION"]
guard = os.environ.get("TL_RUNTIME_GENERATION_FD")
print("parent holding guard", flush=True)
input()
base = Path(base)
env = dict(os.environ, TL_RUNTIME_HOME=runtime_home,
           LD_PRELOAD=preload, TEST_LAUNCHER_WAITING=str(base / "child-waiting"),
           TEST_GC_LOCK=os.path.join(runtime_home, "locks/gc.lock"))
with (base / "child-output").open("w") as out, (base / "child-error").open("w") as err:
    subprocess.Popen([tl, "--generation", generation, "parent"], env=env,
                     stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                     pass_fds=() if guard is None else (int(guard),))
input()
"#;
    write(&fixture.publisher, ".agents/ops/aux_parent.py", helper);
    write(
        &fixture.publisher,
        ".agents/ops/runtime/entries.json",
        r#"{"schema_version":1,"entries":{
        "parent":{"module":"demo"},"aux-parent":{"module":"aux_parent"}
    }}"#,
    );
    commit(&fixture.publisher);
    fixture.runtime(&["update"]);
    let old = fixture.active();
    let old_root = fixture.generation(&old);
    let preload = fixture.base().join("gc-barrier.so");
    {
        let mut cc = Command::new("cc");
        cc.args(["-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-o"])
            .arg(&preload)
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/support/gc_barrier.c"
            ))
            .arg("-ldl");
        success(cc);
    }

    // Use two names for the same runtime so the parent's /proc environment
    // cannot satisfy GC's check for the configured home. flock still applies.
    let alias = fixture.base().join("runtime-alias");
    symlink(&fixture.home, &alias).unwrap();
    let mut parent = HeldProcess::start(
        fixture
            .cmd(
                TL,
                &[
                    "aux-parent",
                    TL,
                    text(&preload),
                    text(fixture.base()),
                    text(&fixture.home),
                ],
            )
            .env("TL_RUNTIME_HOME", &alias)
            .env_remove("TL_RUNTIME_GENERATION_FD"),
    );
    assert_eq!(parent.line(), "parent holding guard");
    for name in ["second", "third"] {
        fixture.publish(name, 0);
        fixture.runtime(&["update"]);
    }
    assert!(old_root.is_dir());

    let gc = {
        let mut gc = HeldProcess::start(
            fixture
                .cmd(SUPERVISOR, &["gc"])
                .env("LD_PRELOAD", &preload)
                .env("TEST_GENERATION_DIRECTORY", &old_root),
        );
        assert_eq!(gc.line(), "gc finished proc scan");
        gc
    };
    writeln!(parent.child.stdin.as_mut().unwrap()).unwrap();
    until(|| fixture.base().join("child-waiting").exists().then_some(()));
    assert_eq!(parent.finish(), None);
    let collected: Value = serde_json::from_str(&gc.finish().unwrap()).unwrap();
    assert_eq!(
        collected["removed"],
        json!([]),
        "GC removed the child's generation"
    );
    let launched: Value = until(|| {
        let stderr = fs::read(fixture.base().join("child-error")).unwrap();
        assert!(stderr.is_empty(), "{}", String::from_utf8_lossy(&stderr));
        serde_json::from_slice(&fs::read(fixture.base().join("child-output")).unwrap()).ok()
    });
    assert_eq!(launched["version"], "first");
    assert_eq!(launched["env"]["TL_RUNTIME_GENERATION"], old);
    assert!(launched["env"]["TL_RUNTIME_GENERATION_FD"].is_string());
    assert!(old_root.is_dir());
}

#[test]
fn launcher_rejects_closed_or_mismatched_generation_descriptors() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let id = fixture.active();
    fixture.publish("different directory", 0);
    fixture.runtime(&["update"]);
    let wrong = fixture.generation(&fixture.active());
    let helper = r#"
import os
import sys

tl, generation, wrong = sys.argv[1:]
os.closerange(3, 1024)
fd = 4
if wrong:
    fd = os.open(wrong, os.O_RDONLY | os.O_DIRECTORY)
    os.set_inheritable(fd, True)
env = dict(os.environ, TL_RUNTIME_GENERATION_FD=str(fd))
os.execve(tl, [tl, "--generation", generation, "parent"], env)
"#;
    let run =
        |wrong: &str| output(fixture.cmd(text(&fixture.python), &["-c", helper, TL, &id, wrong]));
    let closed = run("");
    let mismatched = run(text(&wrong));
    assert_eq!(
        [closed.status.code(), mismatched.status.code()],
        [Some(78), Some(78)]
    );
    for failure in [&closed, &mismatched] {
        let record = assert_launch_failure(failure, "active_generation_invalid");
        assert!(
            record["detail"]
                .as_str()
                .unwrap()
                .contains("TL_RUNTIME_GENERATION_FD")
        );
    }
}

#[test]
fn selection_survives_active_switch_and_gc_between_resolution_and_exec() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let old = fixture.active();
    let mut holder = HeldProcess::start(&mut fixture.cmd(TL, &["parent", "--hold"]));
    holder.line();
    for name in ["second", "third"] {
        fixture.publish(name, 0);
        fixture.runtime(&["update"]);
    }
    success(fixture.cmd(SUPERVISOR, &["pin", &old]));
    success(fixture.cmd(SUPERVISOR, &["pin", "--clear"]));
    holder.finish();

    // The FIFO makes the launcher pause after reading active, with gc.lock held.
    let table = fixture
        .generation(&old)
        .join(".agents/ops/runtime/entries.json");
    let original = fs::read(&table).unwrap();
    fs::set_permissions(table.parent().unwrap(), fs::Permissions::from_mode(0o700)).unwrap();
    fs::remove_file(&table).unwrap();
    success({
        let mut command = Command::new("mkfifo");
        command.arg(&table);
        command
    });
    let mut launcher = HeldProcess::start(&mut fixture.cmd(TL, &["parent", "--hold", "--private"]));
    let mut writer = until(|| {
        match OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&table)
        {
            Ok(file) => Some(file),
            Err(error) if error.raw_os_error() == Some(libc::ENXIO) => None,
            Err(error) => panic!("{error}"),
        }
    });
    assert!(matches!(
        File::open(fixture.home.join("locks/gc.lock"))
            .unwrap()
            .try_lock(),
        Err(TryLockError::WouldBlock)
    ));

    let update = fixture
        .cmd(SUPERVISOR, &["update"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let new = until(|| {
        let id = fixture.active();
        (id != old).then_some(id)
    });
    assert!(fixture.generation(&old).is_dir());
    writer.write_all(&original).unwrap();
    drop(writer);
    let launched: Value = serde_json::from_str(&launcher.line()).unwrap();
    assert_eq!(launched["pid"], launcher.child.id()); // exec replaced tl in the same process.
    assert_eq!(launched["env"]["TL_RUNTIME_GENERATION"], old);
    assert_eq!(launched["version"], "first");
    let result = update.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    fixture.runtime(&["gc"]);
    assert!(fixture.generation(&old).is_dir());
    assert_eq!(launcher.finish().as_deref(), Some("first"));
    let gc = fixture.runtime(&["update"]);
    assert_eq!(gc["outcome"], "unchanged");
    assert!(gc["removed"].as_array().unwrap().contains(&json!(old)));
    assert_launch_failure(
        &output({
            let mut detached = fixture.cmd(TL, &["--generation", &old, "parent"]);
            detached.env_remove("TL_RUNTIME_GENERATION_FD");
            detached
        }),
        "active_generation_invalid",
    );
    assert_eq!(
        fixture.launch(&["parent"])["env"]["TL_RUNTIME_GENERATION"],
        new
    );
}

#[test]
fn parallel_launchers_see_complete_generations_during_repeated_update_and_gc() {
    let fixture = Fixture::new();
    fixture.runtime(&["update"]);
    let barrier = Barrier::new(6);
    std::thread::scope(|tasks| {
        for index in 0..5 {
            let fixture = &fixture;
            let barrier = &barrier;
            tasks.spawn(move || {
                let worktree = fixture
                    .base()
                    .join(format!("parallel old worktree {index}"));
                fs::create_dir(&worktree).unwrap();
                write(
                    &worktree,
                    "demo.py",
                    "raise RuntimeError('caller code was selected')",
                );
                barrier.wait();
                for _ in 0..8 {
                    let mut command = fixture.cmd(TL, &["parent", "parallel"]);
                    command.current_dir(&worktree);
                    let result = parse(&success(command));
                    let id = result["env"]["TL_RUNTIME_GENERATION"].as_str().unwrap();
                    let sha = result["env"]["TL_RUNTIME_SOURCE_SHA"].as_str().unwrap();
                    assert_eq!(
                        result["env"]["TL_RUNTIME_ROOT"],
                        text(&fixture.generation(id))
                    );
                    assert!(id.ends_with(&sha[..12]));
                    assert!(matches!(
                        result["version"].as_str(),
                        Some("first" | "B" | "C" | "D")
                    ));
                    assert_eq!(result["cwd"], text(&worktree));
                }
            });
        }
        barrier.wait();
        for name in ["B", "C", "D"] {
            fixture.publish(name, 0);
            assert_eq!(fixture.runtime(&["update"])["outcome"], "activated");
            fixture.runtime(&["gc"]);
        }
    });
    assert_eq!(fixture.launch(&["parent"])["version"], "D");
}
