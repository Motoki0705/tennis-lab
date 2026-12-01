use crate::{activation::Activation, source::remove_frozen};
use anyhow::{Context, Result};
use std::collections::BTreeSet;
use std::fs::{self, TryLockError};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use tl_core::contract::{Manifest, generation_seq, read_pointer};
use tl_core::files::{Layout, open_generation};
use tl_core::state::{ACTIVE, GenerationState, Index, PARKED, PIN, generation_dirs};

pub fn collect(layout: &Layout, index: &mut Index) -> Result<Vec<String>> {
    if Activation::read(layout)?.is_some() {
        return Ok(Vec::new());
    }
    {
        let guard = layout.gc_lock()?;
        guard.lock()?;
        quarantine_unused(layout, index)?;
    }

    let mut removed = Vec::new();
    for entry in fs::read_dir(layout.generations())? {
        let entry = entry?;
        let name = entry.file_name();
        let Some((kind, id)) = name.to_str().and_then(|name| {
            let (kind, id) = name.split_once('-')?;
            (matches!(kind, ".removing" | ".building") && generation_seq(id).is_some())
                .then_some((kind, id))
        }) else {
            continue;
        };
        remove_frozen(&entry.path())?;
        if let Some(record) = index.generations.get_mut(id)
            && (kind == ".removing" || record.state == GenerationState::Held)
        {
            record.state = GenerationState::Removed;
        }
        if kind == ".removing" {
            removed.push(id.to_owned());
        }
    }
    removed.sort_unstable();
    Ok(removed)
}

fn quarantine_unused(layout: &Layout, index: &mut Index) -> Result<()> {
    let directories = generation_dirs(layout)?;
    let mut protected: BTreeSet<String> = directories
        .iter()
        .rev()
        .take(2)
        .map(|(id, _)| id.clone())
        .collect();
    for name in [ACTIVE, PARKED, PIN] {
        protected.extend(read_pointer(layout, name)?);
    }
    let eligible: Vec<_> = directories
        .into_iter()
        .filter(|(id, _)| !protected.contains(id))
        .collect();
    if eligible.is_empty() {
        return Ok(());
    }
    let references = process_references(layout)?;
    for (id, root) in eligible {
        if references.contains(&id) {
            continue;
        }
        let generation = open_generation(&root)?;
        match generation.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => continue,
            Err(TryLockError::Error(error)) => return Err(error.into()),
        }
        if !index.generations.contains_key(&id) {
            index.insert(&Manifest::read(&root, &id)?);
        }
        let quarantine = layout.generations().join(format!(".removing-{id}"));
        fs::rename(&root, &quarantine).with_context(|| format!("quarantine {id}"))?;
    }
    Ok(())
}

fn process_references(layout: &Layout) -> Result<BTreeSet<String>> {
    // SAFETY: geteuid has no preconditions.
    let uid = unsafe { libc::geteuid() };
    let generations = layout.generations().canonicalize()?;
    let mut references = BTreeSet::new();
    for process in fs::read_dir("/proc")? {
        let process = process?;
        if !process
            .file_name()
            .as_bytes()
            .iter()
            .all(u8::is_ascii_digit)
        {
            continue;
        }
        if proc_option(process.metadata())?.is_none_or(|metadata| metadata.uid() != uid) {
            continue;
        }
        let path = process.path();
        if let Some(environment) = proc_option(fs::read(path.join("environ")))?
            && let Some(id) = generation_in_env(&environment, &layout.home)
        {
            references.insert(id.to_owned());
        }
        if let Some(cwd) = proc_option(fs::read_link(path.join("cwd")))?
            && let Some(id) = generation_in_cwd(&cwd, &generations)
        {
            references.insert(id.to_owned());
        }
    }
    Ok(references)
}

fn proc_option<T>(result: io::Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        // Kernel processes and exited processes have no cwd/environment.
        // Non-dumpable launches are protected by the directory flock.
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
            ) || error.raw_os_error() == Some(libc::ESRCH) =>
        {
            Ok(None)
        }
        Err(error) => Err(error).context("inspect /proc for generation references"),
    }
}

fn generation_in_env<'a>(environment: &'a [u8], home: &Path) -> Option<&'a str> {
    let mut variables = environment.split(|&c| c == 0);
    let runtime = variables
        .clone()
        .find_map(|item| item.strip_prefix(b"TL_RUNTIME_HOME="));
    if runtime.is_some_and(|runtime| runtime != home.as_os_str().as_bytes()) {
        return None;
    }
    let id = variables.find_map(|item| item.strip_prefix(b"TL_RUNTIME_GENERATION="))?;
    std::str::from_utf8(id)
        .ok()
        .filter(|id| generation_seq(id).is_some())
}

fn generation_in_cwd<'a>(cwd: &'a Path, generations: &Path) -> Option<&'a str> {
    let id = cwd
        .strip_prefix(generations)
        .ok()?
        .components()
        .next()?
        .as_os_str()
        .to_str()?;
    generation_seq(id).map(|_| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_environment_matches_whole_keys_ids_and_runtime_home() {
        let home = Path::new("/state/runtime");
        let id = "000001-012345abcdef";
        assert_eq!(
            generation_in_env(b"A=b\0TL_RUNTIME_GENERATION=000001-012345abcdef\0", home),
            Some(id)
        );
        assert_eq!(
            generation_in_env(
                b"TL_RUNTIME_GENERATION=000001-012345abcdef\0TL_RUNTIME_HOME=/other\0",
                home
            ),
            None
        );
        assert_eq!(
            generation_in_env(
                b"XTL_RUNTIME_GENERATION=000001-012345abcdef\0TL_RUNTIME_HOME=/state/runtime\0",
                home
            ),
            None
        );
        assert_eq!(
            generation_in_env(b"TL_RUNTIME_GENERATION=000001-012345abcdef-old\0", home),
            None
        );
    }

    #[test]
    fn proc_cwd_matches_directory_components() {
        let generations = Path::new("/state/runtime/generations");
        assert_eq!(
            generation_in_cwd(
                Path::new("/state/runtime/generations/000001-012345abcdef/sub"),
                generations
            ),
            Some("000001-012345abcdef")
        );
        assert_eq!(
            generation_in_cwd(
                Path::new("/state/runtime/generations-other/000001-012345abcdef"),
                generations
            ),
            None
        );
        assert_eq!(
            generation_in_cwd(
                Path::new("/state/runtime/generations/.building-000001-012345abcdef"),
                generations
            ),
            None
        );
    }
}
