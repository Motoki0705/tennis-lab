use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, symlink};
use std::path::{Path, PathBuf};

pub const MANIFEST: &str = ".tl-generation.json";
pub const ENTRIES: &str = ".agents/ops/runtime/entries.json";
pub const GENERATION_SPEC: &str = ".agents/ops/runtime/generation.json";

#[derive(Debug)]
pub struct Layout {
    pub home: PathBuf,
}

impl Layout {
    pub fn from_env() -> Result<Self> {
        let path = match env::var_os("TL_RUNTIME_HOME") {
            Some(value) => {
                ensure!(!value.is_empty(), "TL_RUNTIME_HOME is empty");
                PathBuf::from(value)
            }
            None => user_home()?.join(".local/state/tennis-lab-agents/runtime"),
        };
        let home = std::path::absolute(path)?;
        Ok(Self { home })
    }

    pub fn generations(&self) -> PathBuf {
        self.home.join("generations")
    }

    pub fn config(&self) -> PathBuf {
        self.home.join("config.json")
    }

    pub fn update_lock(&self) -> Result<File> {
        self.lock_file("update")
    }

    pub fn gc_lock(&self) -> Result<File> {
        self.lock_file("gc")
    }

    fn lock_file(&self, name: &str) -> Result<File> {
        let path = self.home.join("locks").join(format!("{name}.lock"));
        // File::open sets O_CLOEXEC on Unix. All callers lock the same inode.
        let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        ensure!(
            file.metadata()?.is_file(),
            "{} is not a lock file",
            path.display()
        );
        Ok(file)
    }

    pub fn initialize_directories(&self) -> Result<()> {
        for name in ["locks", "generations", "bin"] {
            fs::create_dir_all(self.home.join(name))?;
        }
        for name in ["update.lock", "gc.lock"] {
            let path = self.home.join("locks").join(name);
            OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&path)
                .with_context(|| format!("initialize {}", path.display()))?;
        }
        Ok(())
    }
}

pub fn user_home() -> Result<PathBuf> {
    let path = PathBuf::from(env::var_os("HOME").context("HOME is unset")?);
    ensure!(path.is_absolute(), "HOME must be an absolute path");
    Ok(path)
}

pub fn open_generation(path: &Path) -> Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
        .with_context(|| format!("open generation {}", path.display()))
}

pub fn keep_on_exec(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: The caller owns this live, private descriptor.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

pub fn read_optional_json<T: DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    if exists(path)? {
        return read_json(path).map(Some);
    }
    Ok(None)
}

pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut temp = tempfile::NamedTempFile::new_in(path.parent().context("missing parent")?)?;
    serde_json::to_writer_pretty(&mut temp, value)?;
    writeln!(temp)?;
    temp.as_file().sync_all()?;
    temp.persist(path)
        .with_context(|| format!("replace {}", path.display()))?;
    Ok(())
}

pub fn set_link(path: &Path, target: &Path) -> Result<()> {
    let temp = tempfile::tempdir_in(path.parent().context("missing parent")?)?;
    let link = temp.path().join("link");
    symlink(target, &link)?;
    fs::rename(&link, path).with_context(|| format!("switch {}", path.display()))?;
    Ok(())
}

pub fn exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("inspect {}", path.display())),
    }
}

pub fn unlink(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("remove {}", path.display())),
    }
}
