use crate::{
    activation::{self, Activation, Operation},
    gc, source,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use tl_core::contract::{
    Config, EntryTable, Manifest, SCHEMA, generation_seq, read_pointer, switch_pointer, valid_name,
};
use tl_core::files::{
    Layout, exists, open_generation, read_optional_json, set_link, unlink, write_json,
};
use tl_core::state::{
    ACTIVE, DISABLED_INDEX, GenerationState, INDEX, Index, PARKED, PIN, STATUS, disabled,
    generation_dirs,
};

const ACTIVATION_MARKER: &str = "activated";

fn record_activation(layout: &Layout) -> Result<()> {
    let marker = layout.home.join(ACTIVATION_MARKER);
    if !exists(&marker)? {
        File::create_new(&marker)?.sync_all()?;
        File::open(&layout.home)?.sync_all()?;
    }
    Ok(())
}

pub fn remember_activation(layout: &Layout, index: &Index) -> Result<bool> {
    if exists(&layout.home.join(ACTIVATION_MARKER))? {
        return Ok(true);
    }
    // Preserve activation evidence from runtimes initialized before the marker.
    let observed = index.generations.values().any(|record| {
        matches!(
            record.state,
            GenerationState::Active | GenerationState::Retired
        )
    });
    if observed {
        record_activation(layout)?;
    }
    Ok(observed)
}

pub fn activate(layout: &Layout, id: &str) -> Result<()> {
    // Persist the record before publishing active so interruption remains fail-closed.
    record_activation(layout)?;
    switch_pointer(layout, ACTIVE, id)
}

pub fn locked(layout: &Layout) -> Result<File> {
    let guard = layout.update_lock()?;
    guard.lock()?;
    Ok(guard)
}

pub fn init(layout: &Layout, config: &Config) -> Result<()> {
    check_config(config)?;
    layout.initialize_directories()?;
    let _guard = locked(layout)?;
    if exists(&layout.config())? {
        ensure!(
            &Config::read(layout)? == config,
            "runtime already has a different config"
        );
        return Ok(());
    }
    let path = index_path(layout)?;
    if !exists(&path)? {
        Index::default().write(&path)?;
    }
    write_json(&layout.config(), config)
}

fn check_config(config: &Config) -> Result<()> {
    config.validate()?;
    source::check_executable(&config.python, true)?;
    source::check_executable(&config.cargo, true)?;
    let name = "identify main checkout";
    let paths = source::git_text(
        source::git(config).args([
            "rev-parse",
            "--show-toplevel",
            "--path-format=absolute",
            "--git-dir",
            "--git-common-dir",
        ]),
        name,
    )?;
    let paths: Vec<_> = paths.lines().collect();
    ensure!(
        paths.len() == 3
            && Path::new(paths[0]).canonicalize()? == config.repo_root.canonicalize()?
            && paths[1] == paths[2],
        "repo_root must be the main checkout root"
    );
    source::git_text(
        source::git(config).args(["remote", "get-url", "--", &config.remote]),
        "check Git remote",
    )?;
    source::git_text(
        source::git(config).args(["check-ref-format", &format!("refs/heads/{}", config.branch)]),
        "check Git branch name",
    )?;
    Ok(())
}

pub fn index_path(layout: &Layout) -> Result<PathBuf> {
    let saved = layout.home.join(DISABLED_INDEX);
    if exists(&saved)? {
        return Ok(saved);
    }
    Ok(layout.home.join(INDEX))
}

pub fn passed_generation(layout: &Layout, id: &str) -> Result<Manifest> {
    ensure!(generation_seq(id).is_some(), "invalid generation id {id}");
    let root = layout.generations().join(id);
    open_generation(&root)?;
    let manifest = Manifest::read(&root, id)?;
    manifest.require_passed()?;
    Ok(manifest)
}

pub fn pointer_manifest(layout: &Layout, name: &str) -> Result<Option<Manifest>> {
    read_pointer(layout, name)?
        .map(|id| passed_generation(layout, &id))
        .transpose()
}

pub fn pin(layout: &Layout, id: &str) -> Result<()> {
    let _guard = locked(layout)?;
    Activation::ensure_idle(layout)?;
    ensure!(!disabled(layout)?, "runtime is disabled");
    let config = Config::read(layout)?;
    let path = index_path(layout)?;
    let mut index = Index::read(&path)?;
    let mut manifest = passed_generation(layout, id)?;
    let result = Activation::new(&manifest, Operation::Pin).attempt(
        layout,
        &config,
        &mut index,
        &mut manifest,
        false,
    )?;
    ensure!(
        result.reason.is_none(),
        "pin verification failed: {}",
        json!(result)
    );
    Ok(())
}

pub fn clear_pin(layout: &Layout) -> Result<()> {
    let _guard = locked(layout)?;
    Activation::ensure_idle(layout)?;
    unlink(&layout.home.join(PIN))
}

pub fn disable(layout: &Layout) -> Result<()> {
    let _guard = locked(layout)?;
    Activation::ensure_idle(layout)?;
    let index = layout.home.join(INDEX);
    let saved = layout.home.join(DISABLED_INDEX);
    let active = layout.home.join(ACTIVE);
    let parked = layout.home.join(PARKED);
    let gc_guard = layout.gc_lock()?;
    gc_guard.lock()?;
    ensure!(
        !(exists(&active)? && exists(&parked)?),
        "both active and parked pointers exist"
    );
    if exists(&active)? {
        fs::rename(active, parked)?;
    }
    if exists(&index)? {
        ensure!(
            !exists(&saved)?,
            "both current and disabled index files exist"
        );
        fs::rename(index, saved)?;
    } else {
        ensure!(disabled(layout)?, "index is missing; run tl-runtime repair");
    }
    Ok(())
}

pub fn enable(layout: &Layout, generation: Option<&str>) -> Result<()> {
    let _guard = locked(layout)?;
    Activation::ensure_idle(layout)?;
    if !disabled(layout)? {
        ensure!(
            generation.is_none(),
            "runtime is enabled; use pin to select a generation"
        );
        return Ok(());
    }
    let active = layout.home.join(ACTIVE);
    ensure!(!exists(&active)?, "active exists while disabled");
    let manifest = match generation {
        Some(id) => Some(passed_generation(layout, id)?),
        None => pointer_manifest(layout, PARKED)?,
    };
    let mut current_index = Index::read(&index_path(layout)?)?;
    ensure!(
        manifest.is_some() || !remember_activation(layout, &current_index)?,
        "parked generation is missing; use enable --generation"
    );
    let index = layout.home.join(INDEX);
    let saved = layout.home.join(DISABLED_INDEX);
    let restore_index = exists(&saved)?;
    ensure!(
        !restore_index || !exists(&index)?,
        "both current and disabled index files exist"
    );
    if let Some(mut manifest) = manifest {
        let config = Config::read(layout)?;
        let result = Activation::new(
            &manifest,
            Operation::Enable {
                clear_pin: generation.is_some(),
            },
        )
        .attempt(layout, &config, &mut current_index, &mut manifest, false)?;
        ensure!(
            result.reason.is_none(),
            "enable verification failed: {}",
            json!(result)
        );
    } else {
        let gc_guard = layout.gc_lock()?;
        gc_guard.lock()?;
        activation::restore_index(layout)?;
    }
    Ok(())
}

pub fn repair(layout: &Layout) -> Result<Vec<String>> {
    let _guard = locked(layout)?;
    let mut index = Index::default();
    let (active, mut errors) = match pointer_manifest(layout, ACTIVE) {
        Ok(active) => (active, Vec::new()),
        Err(error) => (None, vec![format!("active: {error:#}")]),
    };
    for (id, path) in generation_dirs(layout)? {
        index.next_seq = index
            .next_seq
            .max(generation_seq(&id).expect("generation directory") + 1);
        match Manifest::read(&path, &id) {
            Ok(manifest) => {
                index.insert(&manifest);
                if index.generations[&id].state == GenerationState::Verified {
                    index.generations.get_mut(&id).expect("inserted").state =
                        GenerationState::Retired;
                }
            }
            Err(error) => errors.push(format!("{id}: {error:#}")),
        }
    }
    for entry in fs::read_dir(layout.generations())? {
        let name = entry?.file_name();
        if let Some(seq) = name
            .to_str()
            .and_then(|name| {
                name.strip_prefix(".building-")
                    .or_else(|| name.strip_prefix(".removing-"))
            })
            .and_then(generation_seq)
        {
            index.next_seq = index.next_seq.max(seq + 1);
        }
    }
    index.reconcile_active(active.as_ref());
    remember_activation(layout, &index)?;
    index.write(&index_path(layout)?)?;
    Ok(errors)
}

pub fn collect(layout: &Layout) -> Result<Vec<String>> {
    let _guard = locked(layout)?;
    let path = index_path(layout)?;
    let mut index = Index::read(&path)?;
    let active = pointer_manifest(layout, ACTIVE)?;
    index.reconcile_active(active.as_ref());
    remember_activation(layout, &index)?;
    let removed = gc::collect(layout, &mut index)?;
    index.write(&path)?;
    Ok(removed)
}

fn inspect<T>(value: Result<T>, label: &str, errors: &mut Vec<String>) -> Option<T> {
    match value {
        Ok(value) => Some(value),
        Err(error) => {
            errors.push(format!("{label}: {error:#}"));
            None
        }
    }
}

pub fn status(layout: &Layout, doctor: bool) -> Value {
    let mut errors = Vec::new();
    let config = inspect(Config::read(layout), "config", &mut errors);
    let disabled = inspect(disabled(layout), "disabled", &mut errors);
    let active = inspect(pointer_manifest(layout, ACTIVE), "active", &mut errors).flatten();
    let parked = inspect(pointer_manifest(layout, PARKED), "parked", &mut errors).flatten();
    let pinned = inspect(pointer_manifest(layout, PIN), "pin", &mut errors).flatten();
    let outcome = inspect(
        read_optional_json::<Value>(&layout.home.join(STATUS)),
        "status.json",
        &mut errors,
    )
    .flatten();
    let mut index = inspect(
        index_path(layout).and_then(|path| Index::read(&path)),
        "index",
        &mut errors,
    );
    if let Some(index) = &mut index {
        index.reconcile_active(active.as_ref());
    }
    let activation = inspect(
        exists(&layout.home.join(ACTIVATION_MARKER)),
        "activated",
        &mut errors,
    );
    let pending_activation =
        inspect(Activation::read(layout), "activation.json", &mut errors).flatten();
    if pending_activation.is_some() {
        errors.push("activation pending; run tl-runtime update --recheck".to_owned());
    }
    if disabled == Some(false) && active.is_none() && (doctor || activation == Some(true)) {
        errors.push("no active generation".to_owned());
    }
    if doctor {
        for lock in [layout.update_lock(), layout.gc_lock()] {
            inspect(lock, "lock", &mut errors);
        }
        if let Some(config) = &config {
            inspect(check_config(config), "configured tools", &mut errors);
        }
        if disabled == Some(true) && active.is_some() {
            errors.push("active exists while disabled".to_owned());
        }
        if let Some(pinned) = &pinned
            && active
                .as_ref()
                .or(parked.as_ref())
                .is_none_or(|generation| generation.id != pinned.id)
        {
            errors.push("pin differs from active or parked generation".to_owned());
        }
        for generation in active.iter().chain(parked.iter()) {
            let root = layout.generations().join(&generation.id);
            inspect(EntryTable::read(&root), "entries", &mut errors);
            for (name, artifact) in &generation.native {
                inspect(
                    check_artifact(&root, name, &artifact.sha256),
                    "native artifact",
                    &mut errors,
                );
            }
        }
    }
    json!({
        "schema_version": SCHEMA,
        "runtime_home": layout.home,
        "active": active,
        "parked": parked,
        "pin": pinned.map(|manifest| manifest.id),
        "activation": pending_activation,
        "disabled": disabled,
        "index": index,
        "last_update": outcome,
        "errors": errors,
        "healthy": errors.is_empty(),
    })
}

fn check_artifact(root: &Path, name: &str, expected: &str) -> Result<()> {
    ensure!(valid_name(name), "invalid native artifact name {name}");
    let file = root.join(".native/bin").join(name);
    source::check_executable(&file, false)?;
    ensure!(
        source::sha256(&file)? == expected,
        "sha256 mismatch: {}",
        file.display()
    );
    Ok(())
}

pub fn install(
    layout: &Layout,
    from: &Path,
    version: Option<&str>,
    link_dir: Option<&Path>,
) -> Result<String> {
    let _guard = locked(layout)?;
    let bin = layout.home.join("bin");
    let commands = ["tl", "tl-runtime"];
    let hashes = commands.map(|name| source::sha256(&from.join(name)));
    let [a, b] = hashes;
    let hashes = [a?, b?];
    let content_version = format!("{}-{}", &hashes[0][..16], &hashes[1][..16]);
    let version = version.unwrap_or(&content_version);
    ensure!(
        valid_name(version) && version.len() <= 100,
        "invalid binary version"
    );
    // Each version keeps both commands under their own names, so a saved
    // version is itself a valid `install --from` directory for a rollback.
    let directory = bin.join("versions").join(version);
    fs::create_dir_all(&directory)?;
    for (name, hash) in commands.iter().zip(hashes) {
        let destination = directory.join(name);
        if !exists(&destination)? {
            source::install_executable(&from.join(name), &destination, Some(&hash))?;
        }
        source::check_executable(&destination, false)?;
        ensure!(
            source::sha256(&destination)? == hash,
            "version {version} already has different {name} bytes"
        );
    }
    if let Some(dir) = link_dir {
        ensure!(dir.is_absolute(), "link directory must be absolute");
        fs::create_dir_all(dir)?;
        for name in commands {
            let link = dir.join(name);
            if exists(&link)? {
                ensure!(
                    fs::symlink_metadata(&link)?.is_symlink(),
                    "refusing to replace {}",
                    link.display()
                );
            }
        }
    }
    for name in commands {
        let alias = bin.join(name);
        set_link(&alias, &PathBuf::from(format!("versions/{version}/{name}")))?;
        if let Some(dir) = link_dir {
            set_link(&dir.join(name), &alias)?;
        }
    }
    Ok(version.to_owned())
}

pub fn install_units(layout: &Layout) -> Result<()> {
    let config = Config::read(layout)?;
    let script = config.repo_root.join(".agents/ops/install_units.sh");
    let status = Command::new("bash")
        .arg(&script)
        .args([
            "--unit",
            "tennis-lab-runtime-update.service",
            "--unit",
            "tennis-lab-runtime-update.timer",
        ])
        .current_dir(&config.repo_root)
        .status()
        .with_context(|| format!("run {}", script.display()))?;
    ensure!(status.success(), "install_units.sh returned {status}");
    Ok(())
}
