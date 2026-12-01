use crate::command::capture;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
use tl_core::contract::{
    Config, EntryTable, LAUNCH_PROTOCOL, Manifest, NativeArtifact, PREPARATION, SCHEMA,
    Verification, VerificationStatus, git_id, valid_name,
};
use tl_core::files::{GENERATION_SPEC, Layout, MANIFEST, exists, open_generation, write_json};
use tl_core::process::now;

const CANDIDATE: &str = "refs/tennis-lab/runtime/candidate";
const GIT_TIMEOUT: Duration = Duration::from_secs(120);
const COMPILE_TIMEOUT: Duration = Duration::from_secs(120);
const COMPILE_DETAIL_BYTES: usize = 4096;

pub fn git(config: &Config) -> Command {
    let mut command = Command::new("git");
    command
        .arg("-C")
        .arg(&config.repo_root)
        .arg("--literal-pathspecs")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_NO_REPLACE_OBJECTS", "1");
    for key in [
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_NAMESPACE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ] {
        command.env_remove(key);
    }
    command
}

pub fn git_text(command: &mut Command, label: &str) -> Result<String> {
    capture(command, label, GIT_TIMEOUT)?
        .require_success(label)?
        .text()
}

pub fn detect(config: &Config) -> Result<String> {
    let branch = format!("refs/heads/{}", config.branch);
    let result = capture(
        git(config).args(["ls-remote", "--exit-code", "--", &config.remote, &branch]),
        "git ls-remote",
        Duration::from_secs(20),
    )?
    .require_success("git ls-remote")?
    .text()?;
    let sha = result
        .trim_end()
        .strip_suffix(&format!("\t{branch}"))
        .context("unexpected ls-remote result")?;
    ensure!(
        git_id(sha),
        "ls-remote did not return exactly one SHA for {branch}"
    );
    Ok(sha.to_owned())
}

pub fn fetch(config: &Config, sha: &str) -> Result<()> {
    let current = git_text(
        git(config).args(["rev-parse", "--verify", "--quiet", CANDIDATE]),
        "read runtime candidate",
    );
    if current.is_ok_and(|current| current.trim() == sha) {
        return Ok(());
    }
    let refspec = format!("+refs/heads/{}:{CANDIDATE}", config.branch);
    git_text(
        git(config).args([
            "fetch",
            "--no-tags",
            "--no-write-fetch-head",
            "--refmap=",
            "--",
            &config.remote,
            &refspec,
        ]),
        "git fetch",
    )?;
    let fetched = git_text(
        git(config).args(["rev-parse", "--verify", &format!("{CANDIDATE}^{{commit}}")]),
        "read fetched candidate",
    )?;
    ensure!(
        fetched.trim() == sha,
        "remote changed during fetch; detected {sha}, fetched {}",
        fetched.trim()
    );
    Ok(())
}

#[derive(Debug, Deserialize, Serialize)]
pub struct GenerationSpec {
    schema_version: u32,
    paths: Vec<String>,
    native: Option<NativeSpec>,
}

#[derive(Debug, Deserialize, Serialize)]
struct NativeSpec {
    workspace: String,
    binaries: Vec<String>,
}

fn normalize_path(path: &mut String) -> Result<()> {
    path.truncate(path.trim_end_matches('/').len());
    ensure!(
        !path
            .split('/')
            .any(|part| matches!(part, "" | "." | ".." | ".git")
                || part.bytes().any(|byte| byte.is_ascii_control()))
            && !matches!(
                path.split('/').next(),
                Some(".native" | ".tl-generation.json")
            ),
        "invalid archive path {path:?}"
    );
    Ok(())
}

impl GenerationSpec {
    pub fn read(config: &Config, sha: &str) -> Result<Self> {
        let text = git_text(
            git(config).args(["show", &format!("{sha}:{GENERATION_SPEC}")]),
            "read generation.json",
        )?;
        let mut spec: Self = serde_json::from_str(&text).context("parse generation.json")?;
        ensure!(
            spec.schema_version == SCHEMA,
            "unsupported generation.json schema"
        );
        ensure!(!spec.paths.is_empty(), "generation.json paths is empty");
        for path in &mut spec.paths {
            normalize_path(path)?;
        }
        spec.paths.sort_unstable();
        ensure!(
            !spec.paths.windows(2).any(|pair| pair[0] == pair[1]),
            "duplicate generation.json path"
        );
        if let Some(native) = &mut spec.native {
            normalize_path(&mut native.workspace)?;
            ensure!(
                spec.paths
                    .iter()
                    .any(|path| Path::new(&native.workspace).starts_with(path)),
                "native workspace must be included in paths"
            );
            native.binaries.sort_unstable();
            ensure!(
                !native.binaries.is_empty()
                    && native.binaries.iter().all(|name| valid_name(name))
                    && !native.binaries.windows(2).any(|pair| pair[0] == pair[1]),
                "native binaries must be distinct, nonempty names"
            );
        }
        Ok(spec)
    }

    pub fn sha256(&self) -> Result<String> {
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(self)?)))
    }

    pub fn tree_ids(&self, config: &Config, sha: &str) -> Result<BTreeMap<String, String>> {
        // One invocation keeps the declared path ordering while resolving both trees and blobs.
        let objects = self.paths.iter().map(|path| format!("{sha}:{path}"));
        let output = git_text(
            git(config).arg("rev-parse").args(objects),
            "resolve generation paths",
        )?;
        let hashes: Vec<_> = output.lines().collect();
        ensure!(
            hashes.len() == self.paths.len() && hashes.iter().all(|hash| git_id(hash)),
            "invalid generation tree IDs"
        );
        Ok(self
            .paths
            .iter()
            .cloned()
            .zip(hashes.into_iter().map(str::to_owned))
            .collect())
    }

    pub fn prepare(
        &self,
        layout: &Layout,
        config: &Config,
        mut manifest: Manifest,
    ) -> Result<Manifest> {
        let staging = building_path(layout, &manifest.id);
        fs::create_dir(&staging)?;
        let label = "git archive";
        let archive = capture(
            git(config)
                .args(["archive", "--format=tar", &manifest.source_sha, "--"])
                .args(&self.paths),
            label,
            GIT_TIMEOUT,
        )?
        .require_success(label)?;
        tar::Archive::new(archive.stdout)
            .unpack(&staging)
            .context("extract git archive")?;
        let canonical = staging.canonicalize()?;
        check_symlinks(&canonical, &canonical)?;
        EntryTable::read(&staging).context("candidate entries.json")?;
        if let Some(native) = &self.native {
            manifest.native = native.build(layout, config, &staging, &manifest.source_sha)?;
        }
        compile_bytecode(config, &staging)?;
        write_json(&staging.join(MANIFEST), &manifest)?;
        freeze(&staging)?;
        fs::rename(staging, layout.generations().join(&manifest.id))?;
        Ok(manifest)
    }
}

impl NativeSpec {
    fn build(
        &self,
        layout: &Layout,
        config: &Config,
        root: &Path,
        sha: &str,
    ) -> Result<BTreeMap<String, NativeArtifact>> {
        let workspace = root.join(&self.workspace);
        let manifest = workspace.join("Cargo.toml");
        ensure!(manifest.is_file(), "{} is missing", manifest.display());
        let tree = git_text(
            git(config).args([
                "rev-parse",
                "--verify",
                &format!("{sha}:{}", self.workspace),
            ]),
            "resolve native workspace tree",
        )?;
        let tree = tree.trim();
        ensure!(git_id(tree), "invalid native workspace tree ID");
        let cache_dir = layout.home.join("native-cache").join(tree);
        fs::create_dir_all(&cache_dir)?;
        let mut missing = Vec::new();
        for binary in &self.binaries {
            if !exists(&cache_dir.join(binary))? {
                missing.push(binary);
            }
        }
        if !missing.is_empty() {
            let target = tempfile::tempdir_in(&cache_dir)?;
            let mut cargo = Command::new(&config.cargo);
            cargo
                .current_dir(&workspace)
                .env("CARGO_TARGET_DIR", target.path())
                .args([
                    "build",
                    "--release",
                    "--locked",
                    "--offline",
                    "--workspace",
                    "--manifest-path",
                ])
                .arg(&manifest);
            for binary in &missing {
                cargo.arg("--bin").arg(binary);
            }
            capture(&mut cargo, "native cargo build", Duration::from_secs(300))?
                .require_success("native cargo build")?;
            for binary in missing {
                install_executable(
                    &target.path().join("release").join(binary),
                    &cache_dir.join(binary),
                    None,
                )?;
            }
        }
        let bin_dir = root.join(".native/bin");
        fs::create_dir_all(&bin_dir)?;
        let mut artifacts = BTreeMap::new();
        for binary in &self.binaries {
            let artifact = cache_dir.join(binary);
            check_executable(&artifact, false)?;
            let destination = bin_dir.join(binary);
            fs::copy(artifact, &destination)?;
            artifacts.insert(
                binary.clone(),
                NativeArtifact {
                    sha256: sha256(&destination)?,
                },
            );
        }
        Ok(artifacts)
    }
}

pub fn new_manifest(
    id: String,
    source_sha: String,
    tree_ids: BTreeMap<String, String>,
    spec_sha256: String,
) -> Manifest {
    let timestamp = now();
    Manifest {
        schema_version: SCHEMA,
        seq: tl_core::contract::generation_seq(&id).expect("allocated generation ID"),
        id,
        source_sha,
        tree_ids,
        spec_sha256: Some(spec_sha256),
        launch_protocol: LAUNCH_PROTOCOL,
        preparation: PREPARATION,
        created_at: timestamp,
        verification: Verification {
            status: VerificationStatus::Pending,
            checks: serde_json::Value::Null,
            at: timestamp,
            reason: None,
            detail: None,
        },
        native: BTreeMap::new(),
    }
}

pub fn building_path(layout: &Layout, id: &str) -> PathBuf {
    layout.generations().join(format!(".building-{id}"))
}

pub fn restore_verification(layout: &Layout, id: &str) -> Result<()> {
    let staging = building_path(layout, id);
    if exists(&staging)? {
        let root = layout.generations().join(id);
        ensure!(!exists(&root)?, "activation candidate has two directories");
        open_generation(&staging)?;
        Manifest::read(&staging, id)?;
        freeze(&staging)?;
        fs::rename(staging, root)?;
    }
    Ok(())
}

pub fn finish_verification(layout: &Layout, manifest: &Manifest) -> Result<()> {
    let root = layout.generations().join(&manifest.id);
    let staging = building_path(layout, &manifest.id);
    // Remove the still-ineligible directory from the namespace while finalizing
    // its manifest. Every directory visible by ID has a frozen tree.
    fs::rename(&root, &staging)?;
    let frozen = fs::metadata(&staging)?.permissions();
    fs::set_permissions(&staging, fs::Permissions::from_mode(frozen.mode() | 0o200))?;
    let path = staging.join(MANIFEST);
    write_json(&path, manifest)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o400))?;
    fs::set_permissions(&staging, frozen)?;
    fs::rename(&staging, &root)?;
    Ok(())
}

/// Write the bytecode that launches read, while the staging tree is writable.
///
/// A frozen generation cannot hold `__pycache__` writes, so without this step
/// every launch recompiles each imported module. The Launcher executes
/// `python -P -m` without `-O`, so optimization level 0 is the bytecode it
/// reads. `unchecked-hash` pycs are used without consulting the source: the
/// tree never changes after freezing, timestamp pycs would depend on archive
/// mtimes, and checked hashes would reread every source on each import.
/// `-I` keeps the candidate tree and caller environment out of compileall.
fn compile_bytecode(config: &Config, root: &Path) -> Result<()> {
    let label = "compile bytecode";
    let captured = capture(
        Command::new(&config.python).current_dir(root).args([
            "-I",
            "-m",
            "compileall",
            "-q",
            "-j",
            "0",
            "-o",
            "0",
            "--invalidation-mode",
            "unchecked-hash",
            ".",
        ]),
        label,
        COMPILE_TIMEOUT,
    )?;
    if !captured.status.success() {
        let status = captured.status;
        let stderr = captured.stderr.clone();
        // compileall reports each failing file on stdout.
        let stdout = captured.text()?;
        let mut detail = format!("{} {}", stdout.trim(), stderr.trim());
        if detail.len() > COMPILE_DETAIL_BYTES {
            let mut end = COMPILE_DETAIL_BYTES;
            while !detail.is_char_boundary(end) {
                end -= 1;
            }
            detail.truncate(end);
        }
        bail!("{label}: {status}: {}", detail.trim());
    }
    Ok(())
}

fn check_symlinks(path: &Path, root: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.is_symlink() {
        ensure!(
            !fs::read_link(path)?.is_absolute(),
            "absolute archived link: {}",
            path.display()
        );
        let target = path
            .canonicalize()
            .with_context(|| format!("resolve archived link {}", path.display()))?;
        ensure!(
            target.starts_with(root),
            "archived link escapes the generation: {}",
            path.display()
        );
    } else if metadata.is_dir() {
        for entry in fs::read_dir(path)? {
            check_symlinks(&entry?.path(), root)?;
        }
    }
    Ok(())
}

fn freeze(path: &Path) -> Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.is_symlink() {
        return Ok(());
    }
    if metadata.is_dir() {
        for entry in fs::read_dir(path)? {
            freeze(&entry?.path())?;
        }
    }
    fs::set_permissions(path, fs::Permissions::from_mode(metadata.mode() & 0o7555))?;
    Ok(())
}

pub fn remove_frozen(path: &Path) -> Result<()> {
    fn unlock_dirs(path: &Path) -> Result<()> {
        let metadata = fs::symlink_metadata(path)?;
        if metadata.is_dir() {
            fs::set_permissions(path, fs::Permissions::from_mode(metadata.mode() | 0o700))?;
            for entry in fs::read_dir(path)? {
                unlock_dirs(&entry?.path())?;
            }
        }
        Ok(())
    }
    ensure!(
        fs::symlink_metadata(path)?.is_dir(),
        "{} is not a managed directory",
        path.display()
    );
    unlock_dirs(path)?;
    fs::remove_dir_all(path).with_context(|| format!("remove {}", path.display()))
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

pub fn check_executable(path: &Path, allow_symlink: bool) -> Result<()> {
    let metadata = if allow_symlink {
        fs::metadata(path)
    } else {
        fs::symlink_metadata(path)
    }
    .with_context(|| format!("inspect {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.mode() & 0o111 != 0,
        "{} is not executable",
        path.display()
    );
    Ok(())
}

pub fn install_executable(
    source: &Path,
    destination: &Path,
    expected_sha: Option<&str>,
) -> Result<()> {
    check_executable(source, true)?;
    let mut temp =
        tempfile::NamedTempFile::new_in(destination.parent().context("missing bin directory")?)?;
    io::copy(&mut File::open(source)?, &mut temp)?;
    if let Some(expected) = expected_sha {
        ensure!(
            sha256(temp.path())? == expected,
            "{} changed during install",
            source.display()
        );
    }
    temp.as_file()
        .set_permissions(fs::Permissions::from_mode(0o555))?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(destination)
        .with_context(|| format!("install {}", destination.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::normalize_path;

    #[test]
    fn archive_paths_reject_root_and_reserved_or_escaping_names() {
        let mut path = ".agents/ops/".to_string();
        normalize_path(&mut path).unwrap();
        assert_eq!(path, ".agents/ops");
        for path in [
            "",
            ".",
            "/",
            "/etc",
            "../repo",
            "a/../b",
            "a//b",
            "a/.git/config",
            ".native/bin",
            ".tl-generation.json",
        ] {
            assert!(normalize_path(&mut path.into()).is_err(), "{path}");
        }
    }
}
