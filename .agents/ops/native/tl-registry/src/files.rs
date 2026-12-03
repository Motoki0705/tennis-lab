use crate::error::{Error, Result};
use crate::json::Strict;
use rustix::fs::{self, AtFlags, Dir, FileType, Mode, OFlags, Stat};
use rustix::io::Errno;
use rustix::process::geteuid;
use serde::Serialize;
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Write};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::rc::Rc;
use std::time::Instant;

pub(crate) const INDEX: &str = "registry.json";
pub(crate) const BACKUP: &str = "registry-v1.backup.json";
pub(crate) const JOURNAL: &str = "worktree-expiry-transaction.json";
const LOCK: &str = "registry.lock";
const NOFOLLOW: AtFlags = AtFlags::SYMLINK_NOFOLLOW;

fn same_inode(a: &Stat, b: &Stat) -> bool {
    a.st_dev == b.st_dev && a.st_ino == b.st_ino
}

fn same_content_metadata(a: &Stat, b: &Stat) -> bool {
    same_inode(a, b)
        && (a.st_size, a.st_mtime, a.st_mtime_nsec) == (b.st_size, b.st_mtime, b.st_mtime_nsec)
}

pub(crate) fn same_fingerprint(a: &Stat, b: &Stat) -> bool {
    same_content_metadata(a, b) && (a.st_ctime, a.st_ctime_nsec) == (b.st_ctime, b.st_ctime_nsec)
}

pub(crate) fn same_stamp(a: Option<Stat>, b: Option<Stat>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => same_fingerprint(&a, &b),
        (None, None) => true,
        _ => false,
    }
}

fn io_error(path: &str, reason: &'static str, err: Errno) -> Error {
    Error::file(reason, path, "file", path, Some(err.raw_os_error()))
}

fn check_file(
    stat: &Stat,
    path: &str,
    entry: &'static str,
    location: &str,
    allow_unlinked: bool,
) -> Result<()> {
    let kind = FileType::from_raw_mode(stat.st_mode);
    let reason = if kind == FileType::Symlink {
        "symlink"
    } else if kind != FileType::RegularFile {
        "not_regular"
    } else if stat.st_uid != geteuid().as_raw() {
        "wrong_owner"
    } else if stat.st_nlink == 0 && !allow_unlinked {
        "file_unlinked"
    } else if stat.st_nlink > 1 {
        "hardlink"
    } else if stat.st_mode & 0o022 != 0 {
        "shared_write"
    } else {
        return Ok(());
    };
    Err(Error::file(reason, path, entry, location, None))
}

fn metadata(
    dir: BorrowedFd<'_>,
    name: &str,
    path: &str,
    entry: &'static str,
    location: &str,
) -> Result<Option<Stat>> {
    match fs::statat(dir, name, NOFOLLOW) {
        Ok(stat) => {
            check_file(&stat, path, entry, location, false)?;
            Ok(Some(stat))
        }
        Err(Errno::NOENT) => Ok(None),
        Err(err) => Err(io_error(path, "access_failed", err)),
    }
}

pub(crate) struct Files {
    root: Option<Rc<OwnedFd>>,
    parents: Option<Rc<OwnedFd>>,
    lock: Option<OwnedFd>,
}

impl Files {
    pub fn new(root: Option<OwnedFd>, lock: Option<OwnedFd>) -> Self {
        Self {
            root: root.map(Rc::new),
            parents: None,
            lock,
        }
    }

    pub fn writable(&self) -> bool {
        self.lock.is_some()
    }

    pub fn locked(&self) -> Result<()> {
        if !self.writable() {
            return Err(Error::protocol(
                "native registry writes require the locked descriptor",
            ));
        }
        self.verify()
    }

    pub fn ensure_parents(&mut self, create: bool) -> Result<()> {
        if self.parents.is_some() {
            return self.verify();
        }
        let Some(root) = self.root.as_ref() else {
            return Ok(());
        };
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        if create {
            match fs::mkdirat(root, "parents", Mode::RUSR | Mode::WUSR | Mode::XUSR) {
                Ok(()) | Err(Errno::EXIST) => {}
                Err(err) => return Err(io_error(INDEX, "write_failed", err)),
            }
        }
        let dir = match fs::openat(root, "parents", flags, Mode::empty()) {
            Ok(dir) => dir,
            Err(Errno::NOENT) if !create => return Ok(()),
            Err(err @ (Errno::LOOP | Errno::NOTDIR)) => {
                let location = fs::statat(root, "parents", NOFOLLOW)
                    .map_err(|err| io_error(INDEX, "access_failed", err))?;
                let reason = if FileType::from_raw_mode(location.st_mode) == FileType::Symlink {
                    "symlink"
                } else {
                    "not_directory"
                };
                return Err(Error::file(
                    reason,
                    INDEX,
                    "directory",
                    "parents",
                    Some(err.raw_os_error()),
                ));
            }
            Err(err) => return Err(io_error(INDEX, "access_failed", err)),
        };
        let info = fs::fstat(&dir).map_err(|err| io_error(INDEX, "access_failed", err))?;
        if info.st_uid != geteuid().as_raw() {
            return Err(Error::file(
                "wrong_owner",
                INDEX,
                "directory",
                "parents",
                None,
            ));
        }
        if info.st_mode & 0o022 != 0 {
            return Err(Error::file(
                "shared_write",
                INDEX,
                "directory",
                "parents",
                None,
            ));
        }
        self.parents = Some(Rc::new(dir));
        self.verify()
    }

    pub fn verify(&self) -> Result<()> {
        let Some(root) = self.root.as_ref() else {
            return Ok(());
        };
        if let Some(lock) = self.lock.as_ref() {
            let original = fs::fstat(lock).map_err(|err| io_error(LOCK, "access_failed", err))?;
            if !metadata(root.as_fd(), LOCK, LOCK, "file", LOCK)?
                .is_some_and(|current| same_inode(&current, &original))
            {
                return Err(Error::file("lock_changed", LOCK, "file", LOCK, None));
            }
        }
        if let Some(parents) = self.parents.as_ref() {
            let original =
                fs::fstat(parents).map_err(|err| io_error(INDEX, "access_failed", err))?;
            let current = match fs::statat(root, "parents", NOFOLLOW) {
                Ok(info) => info,
                Err(Errno::NOENT) => {
                    return Err(Error::file(
                        "directory_changed",
                        INDEX,
                        "directory",
                        "parents",
                        None,
                    ));
                }
                Err(err) => return Err(io_error(INDEX, "access_failed", err)),
            };
            let reason = if FileType::from_raw_mode(current.st_mode) == FileType::Symlink {
                "symlink"
            } else if current.st_uid != geteuid().as_raw() {
                "wrong_owner"
            } else if current.st_mode & 0o022 != 0 {
                "shared_write"
            } else if !same_inode(&current, &original) {
                "directory_changed"
            } else {
                return Ok(());
            };
            return Err(Error::file(reason, INDEX, "directory", "parents", None));
        }
        Ok(())
    }

    fn directory(&self, path: &str) -> Option<(&Rc<OwnedFd>, &str)> {
        if path.starts_with("parents/") {
            self.parents.as_ref().map(|dir| (dir, "parents/"))
        } else {
            self.root.as_ref().map(|dir| (dir, ""))
        }
    }

    pub fn stat(&self, path: &str) -> Result<Option<Stat>> {
        let Some((dir, prefix)) = self.directory(path) else {
            return Ok(None);
        };
        metadata(dir.as_fd(), &path[prefix.len()..], path, "file", path)
    }

    pub fn pin(&self, path: &str) -> Result<Option<PinnedFile>> {
        let Some((dir, prefix)) = self.directory(path) else {
            return Ok(None);
        };
        let name = &path[prefix.len()..];
        for _ in 0..3 {
            let Some(expected) = self.stat(path)? else {
                return Ok(None);
            };
            let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
            let fd = match fs::openat(dir, name, flags, Mode::empty()) {
                Ok(fd) => fd,
                Err(Errno::NOENT) => continue,
                Err(Errno::LOOP) => return Err(Error::file("symlink", path, "file", path, None)),
                Err(err) => return Err(io_error(path, "access_failed", err)),
            };
            let stamp = fs::fstat(&fd).map_err(|err| io_error(path, "access_failed", err))?;
            if stamp.st_nlink == 0 || !same_fingerprint(&expected, &stamp) {
                continue;
            }
            check_file(&stamp, path, "file", path, false)?;
            return Ok(Some(PinnedFile {
                stamp,
                file: Rc::new(fd.into()),
            }));
        }
        Err(Error::file("file_changed", path, "file", path, None))
    }

    pub fn read_json(&self, path: &str, reads: &mut Reads) -> Result<Option<Value>> {
        self.pin(path)?
            .map(|file| file.json(path, reads))
            .transpose()
    }

    pub fn prepare(&self, path: &str, bytes: &[u8]) -> Result<Prepared> {
        let (dir, prefix) = self
            .directory(path)
            .ok_or_else(|| Error::protocol("missing pinned registry directory"))?;
        let name = path[prefix.len()..].to_owned();
        self.stat(path)?;
        let legacy = format!("{name}.tmp");
        metadata(
            dir.as_fd(),
            &legacy,
            path,
            "legacy_temporary",
            &format!("{prefix}{legacy}"),
        )?;
        let temp_prefix = format!(".{name}.");
        for entry in Dir::read_from(dir).map_err(|err| io_error(path, "write_failed", err))? {
            let entry = entry.map_err(|err| io_error(path, "write_failed", err))?;
            if let Ok(candidate) = entry.file_name().to_str()
                && candidate.starts_with(&temp_prefix)
                && candidate.ends_with(".tmp")
            {
                metadata(
                    dir.as_fd(),
                    candidate,
                    path,
                    "temporary",
                    &format!("{prefix}{candidate}"),
                )?;
            }
        }

        let mut token = [0_u8; 16];
        getrandom::fill(&mut token)
            .map_err(|_| Error::file("write_failed", path, "file", path, None))?;
        let token = u128::from_ne_bytes(token);
        let temporary = format!("{temp_prefix}{token:032x}.tmp");
        let location = format!("{prefix}{temporary}");
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let fd = match fs::openat(dir, temporary.as_str(), flags, Mode::RUSR | Mode::WUSR) {
            Ok(fd) => fd,
            Err(Errno::EXIST) => {
                metadata(dir.as_fd(), &temporary, path, "temporary", &location)?;
                return Err(Error::file(
                    "temporary_collision",
                    path,
                    "temporary",
                    location,
                    None,
                ));
            }
            Err(err) => return Err(io_error(path, "write_failed", err)),
        };
        let stamp = fs::fstat(&fd).map_err(|err| io_error(path, "write_failed", err))?;
        let mut prepared = Prepared {
            dir: dir.clone(),
            path: path.to_owned(),
            name,
            temporary,
            location,
            stamp,
            file: fd.into(),
        };
        prepared
            .file
            .write_all(bytes)
            .and_then(|()| prepared.file.sync_all())
            .map_err(|err| Error::file("write_failed", path, "file", path, err.raw_os_error()))?;
        Ok(prepared)
    }

    pub fn fsync_directories(&self) -> Result<()> {
        for dir in self.parents.iter().chain(&self.root) {
            fs::fsync(dir).map_err(|err| io_error(INDEX, "write_failed", err))?;
        }
        Ok(())
    }

    pub fn remove_journal(&self) -> Result<()> {
        self.remove(JOURNAL)?;
        let (root, _) = self
            .directory(JOURNAL)
            .expect("journal directory is pinned");
        fs::fsync(root).map_err(|err| io_error(JOURNAL, "write_failed", err))
    }

    pub fn remove(&self, path: &str) -> Result<()> {
        self.stat(path)?;
        let (dir, prefix) = self
            .directory(path)
            .ok_or_else(|| Error::protocol("missing pinned registry directory"))?;
        fs::unlinkat(dir, &path[prefix.len()..], AtFlags::empty())
            .map_err(|err| io_error(path, "write_failed", err))
    }
}

#[derive(Clone)]
pub(crate) struct PinnedFile {
    pub stamp: Stat,
    file: Rc<File>,
}

impl PinnedFile {
    pub fn same_inode(&self, other: &Self) -> bool {
        same_inode(&self.stamp, &other.stamp)
    }

    pub fn bytes(&self, path: &str, reads: &mut Reads) -> Result<Vec<u8>> {
        let started = reads.enabled.then(Instant::now);
        self.check(path)?;
        // Each saved inode is read from offset zero, including after a rename.
        let mut reader =
            std::io::BufReader::new(self.file.try_clone().map_err(|err| {
                Error::file("access_failed", path, "file", path, err.raw_os_error())
            })?);
        use std::io::Seek;
        let mut bytes = Vec::new();
        reader
            .rewind()
            .and_then(|()| reader.read_to_end(&mut bytes))
            .map_err(|err| Error::file("access_failed", path, "file", path, err.raw_os_error()))?;
        self.check(path)?;
        if let Some(started) = started {
            reads.entries.push((
                path.to_owned(),
                bytes.len(),
                started.elapsed().as_secs_f64(),
            ));
        }
        Ok(bytes)
    }

    fn check(&self, path: &str) -> Result<()> {
        let current =
            fs::fstat(self.file.as_ref()).map_err(|err| io_error(path, "access_failed", err))?;
        check_file(&current, path, "file", path, true)?;
        if same_fingerprint(&self.stamp, &current)
            || (current.st_nlink == 0 && same_content_metadata(&self.stamp, &current))
        {
            Ok(())
        } else {
            Err(Error::file("file_changed", path, "file", path, None))
        }
    }

    pub fn json(&self, path: &str, reads: &mut Reads) -> Result<Value> {
        let bytes = self.bytes(path, reads)?;
        let Strict(value) = serde_json::from_slice(&bytes)
            .map_err(|err| Error::registry("registry_json", path, err.to_string()))?;
        if !value.is_object() {
            return Err(Error::registry(
                "registry_format",
                path,
                "registry entry must be an object",
            ));
        }
        Ok(value)
    }
}

#[derive(Default, Serialize)]
#[serde(transparent)]
pub(crate) struct Reads {
    #[serde(skip)]
    pub enabled: bool,
    pub entries: Vec<(String, usize, f64)>,
}

pub(crate) struct Prepared {
    dir: Rc<OwnedFd>,
    pub path: String,
    name: String,
    temporary: String,
    location: String,
    stamp: Stat,
    file: File,
}

impl Prepared {
    pub fn publish(&self) -> Result<()> {
        metadata(self.dir.as_fd(), &self.name, &self.path, "file", &self.path)?;
        let current = metadata(
            self.dir.as_fd(),
            &self.temporary,
            &self.path,
            "temporary",
            &self.location,
        )?;
        if !current.is_some_and(|current| same_inode(&current, &self.stamp)) {
            return Err(Error::file(
                "temporary_changed",
                &self.path,
                "temporary",
                &self.location,
                None,
            ));
        }
        fs::renameat(
            &self.dir,
            self.temporary.as_str(),
            &self.dir,
            self.name.as_str(),
        )
        .map_err(|err| io_error(&self.path, "write_failed", err))
    }

    pub fn restore(&self, backup: Option<&Self>) -> Result<()> {
        if !self.matches(&self.name) {
            return Err(Error::file(
                "file_changed",
                &self.path,
                "file",
                &self.path,
                None,
            ));
        }
        if let Some(backup) = backup {
            backup.publish()
        } else {
            fs::unlinkat(&self.dir, self.name.as_str(), AtFlags::empty())
                .map_err(|err| io_error(&self.path, "write_failed", err))
        }
    }

    fn matches(&self, name: &str) -> bool {
        fs::statat(&self.dir, name, NOFOLLOW).is_ok_and(|current| same_inode(&current, &self.stamp))
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        if self.matches(&self.temporary) {
            let _ = fs::unlinkat(&self.dir, self.temporary.as_str(), AtFlags::empty());
        }
    }
}
