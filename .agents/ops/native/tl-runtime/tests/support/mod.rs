use serde_json::{Value, json};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

pub const TL: &str = env!("CARGO_BIN_EXE_tl");
pub const SUPERVISOR: &str = env!("CARGO_BIN_EXE_tl-runtime");
const ENTRIES: &str = ".agents/ops/runtime/entries.json";
const DEFINITION: &str = ".agents/ops/runtime/generation.json";
const STUB: &str = r#"
import ctypes
import json
import os
from pathlib import Path
import sys

if "--private" in sys.argv:
    assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0  # PR_SET_DUMPABLE
keys = (
    "PYTHONPATH", "PYTHONHOME", "TL_RUNTIME_CALLER_PYTHONPATH",
    "TL_RUNTIME_GENERATION", "TL_RUNTIME_ROOT", "TL_RUNTIME_SOURCE_SHA",
    "TL_REPO_ROOT", "TL_RUNTIME_HOME", "TL_RUNTIME_LAUNCH_NS",
    "TL_RUNTIME_GENERATION_FD", "TL_RUNTIME_LAUNCH_PID",
)
locks = []
for path in Path("/proc/self/fd").iterdir():
    try:
        locks.append(os.readlink(path))
    except FileNotFoundError:
        pass
root = Path(os.environ["TL_RUNTIME_ROOT"])
version = root / ".agents/ops/version"
print(json.dumps({
    "argv": sys.argv[1:], "env": {key: os.environ.get(key) for key in keys},
    "cwd": os.getcwd(), "version": version.read_text(), "locks": locks,
    "pid": os.getpid(), "safe_path": sys.flags.safe_path,
}), flush=True)
if "--hold" in sys.argv:
    input()
    print(version.read_text(), flush=True)
"#;
const VERIFY: &str = r#"
import json
import os
from pathlib import Path
import sys
assert sys.argv[1:] == ["--json"]
assert sys.flags.safe_path
assert "PYTHONHOME" not in os.environ
root = Path(os.environ["TL_RUNTIME_ROOT"])
assert root == Path.cwd() and not (root / ".git").exists()
assert root.name == os.environ["TL_RUNTIME_GENERATION"]
home = Path(os.environ["TL_RUNTIME_HOME"])
override = home / ("verify-exit-" + root.name)
if not override.exists():
    override = home / "verify-exit"
mode = (override if override.exists() else root / ".agents/ops/verify-exit").read_text()
with (home / "verify-calls").open("a") as calls:
    calls.write(root.name + "\n")
result = {
    "schema_version": 1,
    "status": "passed" if int(mode) == 0 else "failed",
    "reason": "passed" if int(mode) == 0 else "fixture_failure",
    "checks": {"mode": int(mode), "version": (root / ".agents/ops/version").read_text()},
}
if int(mode) != 0:
    result["detail"] = "fixture verify mode " + mode
print(json.dumps(result))
sys.exit(int(mode))
"#;

pub struct Fixture {
    temp: tempfile::TempDir,
    pub home: PathBuf,
    pub publisher: PathBuf,
    pub repo: PathBuf,
    pub caller: PathBuf,
    pub python: PathBuf,
    pub original_sha: String,
}

impl Fixture {
    pub fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        let origin = base.join("origin.git");
        let home = base.join("runtime-home");
        let publisher = base.join("publisher");
        let repo = base.join("main-checkout");
        let caller = base.join("old worktree");
        fs::create_dir(&publisher).unwrap();
        fs::create_dir(&caller).unwrap();
        fs::write(
            caller.join("demo.py"),
            "raise RuntimeError('old checkout was executed')",
        )
        .unwrap();
        git(
            base,
            [
                "init",
                "-q",
                "--bare",
                "--initial-branch=main",
                origin.to_str().unwrap(),
            ],
        );
        git(&publisher, ["init", "-q", "--initial-branch=main"]);
        git(
            &publisher,
            ["remote", "add", "origin", origin.to_str().unwrap()],
        );
        write_source(&publisher, "first", 0);
        let original_sha = commit(&publisher);
        git(
            base,
            [
                "clone",
                "-q",
                origin.to_str().unwrap(),
                repo.to_str().unwrap(),
            ],
        );
        let mut python_command = Command::new("python3");
        python_command.args(["-c", "import sys; print(sys.executable)"]);
        let python = String::from_utf8(success(python_command).stdout).unwrap();
        let python = PathBuf::from(python.trim());
        let fixture = Self {
            temp,
            home,
            publisher,
            repo,
            caller,
            python,
            original_sha,
        };
        fixture.init(Path::new(env!("CARGO")));
        fixture
    }

    pub fn base(&self) -> &Path {
        self.temp.path()
    }

    pub fn cmd(&self, name: &str, args: &[&str]) -> Command {
        let mut command = Command::new(name);
        command
            .args(args)
            .current_dir(&self.caller)
            .env("TL_RUNTIME_HOME", &self.home)
            .env("XDG_STATE_HOME", self.base().join("state"))
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH");
        command
    }

    pub fn init(&self, cargo: &Path) {
        success(self.cmd(
            SUPERVISOR,
            &[
                "init",
                "--repo-root",
                text(&self.repo),
                "--python",
                text(&self.python),
                "--cargo",
                text(cargo),
            ],
        ));
    }

    pub fn runtime(&self, args: &[&str]) -> Value {
        parse(&success(self.cmd(SUPERVISOR, args)))
    }

    pub fn launch(&self, args: &[&str]) -> Value {
        parse(&success(self.cmd(TL, args)))
    }

    pub fn publish(&self, label: &str, verify_code: u8) -> String {
        write(&self.publisher, ".agents/ops/version", label);
        write(
            &self.publisher,
            ".agents/ops/verify-exit",
            &verify_code.to_string(),
        );
        commit(&self.publisher)
    }

    pub fn active(&self) -> String {
        let link = fs::read_link(self.home.join("active")).unwrap();
        assert_eq!(link.parent(), Some(Path::new("generations")));
        link.file_name().unwrap().to_str().unwrap().to_owned()
    }

    pub fn generation(&self, id: &str) -> PathBuf {
        self.home.join("generations").join(id)
    }

    pub fn manifest(&self, id: &str) -> Value {
        read(&self.generation(id).join(".tl-generation.json"))
    }

    pub fn verify_count(&self) -> usize {
        fs::read_to_string(self.home.join("verify-calls"))
            .unwrap()
            .lines()
            .count()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Restore temporary directory permissions so TempDir can remove the fixture.
        fn thaw(path: &Path) {
            if let Ok(metadata) = fs::symlink_metadata(path)
                && metadata.is_dir()
            {
                let _ = fs::set_permissions(
                    path,
                    fs::Permissions::from_mode(metadata.permissions().mode() | 0o700),
                );
                for entry in fs::read_dir(path).into_iter().flatten().flatten() {
                    thaw(&entry.path());
                }
            }
        }
        thaw(&self.home.join("generations"));
    }
}

pub fn write_source(root: &Path, label: &str, verify_code: u8) {
    write(
        root,
        ENTRIES,
        r#"{"schema_version":1,"entries":{"parent":{"module":"demo"}}}"#,
    );
    write(
        root,
        DEFINITION,
        r#"{"schema_version":1,"paths":[".agents/ops/"]}"#,
    );
    write(root, ".agents/ops/demo.py", STUB);
    write(root, ".agents/ops/runtime/__init__.py", "");
    write(root, ".agents/ops/runtime/verify.py", VERIFY);
    write(root, ".agents/ops/version", label);
    write(root, ".agents/ops/verify-exit", &verify_code.to_string());
}

pub fn add_native(root: &Path) {
    write(
        root,
        DEFINITION,
        &json!({
            "schema_version": 1, "paths": [".agents/ops", "component"],
            "native": {"workspace": "component", "binaries": ["stub-native"]}
        })
        .to_string(),
    );
    write(
        root,
        "component/Cargo.toml",
        "[package]\nname = \"stub-native\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write(
        root,
        "component/Cargo.lock",
        "version = 4\n\n[[package]]\nname = \"stub-native\"\nversion = \"0.1.0\"\n",
    );
    write(
        root,
        "component/src/main.rs",
        "fn main() { println!(\"from native\"); }\n",
    );
}

pub fn text(path: &Path) -> &str {
    path.to_str().unwrap()
}

pub fn write(root: &Path, name: &str, data: &str) {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, data).unwrap();
}

pub fn write_executable(path: &Path, content: &str) {
    fs::write(path, content).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

pub fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

pub fn parse(output: &Output) -> Value {
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stdout)))
}

pub fn output(mut command: Command) -> Output {
    command
        .output()
        .unwrap_or_else(|e| panic!("{command:?}: {e}"))
}

pub fn success(mut command: Command) -> Output {
    let result = command
        .output()
        .unwrap_or_else(|error| panic!("{command:?}: {error}"));
    assert!(
        result.status.success(),
        "{command:?}: {}\n{}\n{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    result
}

pub fn git<const N: usize>(repo: &Path, args: [&str; N]) -> String {
    let mut command = Command::new("git");
    command
        .arg("-C")
        .arg(repo)
        .args([
            "-c",
            "user.name=Testing",
            "-c",
            "user.email=fixtures@example.invalid",
            "-c",
            "commit.gpgSign=false",
        ])
        .args(args)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1");
    String::from_utf8(success(command).stdout)
        .unwrap()
        .trim()
        .to_owned()
}

pub fn commit(repo: &Path) -> String {
    git(repo, ["add", "."]);
    git(repo, ["commit", "-qm", "candidate"]);
    git(repo, ["push", "-q", "origin", "main"]);
    git(repo, ["rev-parse", "HEAD"])
}

pub struct HeldProcess {
    pub child: Child,
    reader: BufReader<std::process::ChildStdout>,
}

impl HeldProcess {
    pub fn start(command: &mut Command) -> Self {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let reader = BufReader::new(child.stdout.take().unwrap());
        Self { child, reader }
    }

    pub fn line(&mut self) -> String {
        let mut line = String::new();
        assert_ne!(
            self.reader.read_line(&mut line).unwrap(),
            0,
            "process exited before signaling"
        );
        line.trim_end().to_owned()
    }

    pub fn finish(mut self) -> Option<String> {
        writeln!(self.child.stdin.take().unwrap()).unwrap();
        let mut line = String::new();
        self.reader.read_line(&mut line).unwrap();
        assert!(self.child.wait().unwrap().success());
        (!line.is_empty()).then(|| line.trim_end().to_owned())
    }
}

impl Drop for HeldProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
