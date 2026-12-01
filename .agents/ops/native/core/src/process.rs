use crate::contract::Config;
use crate::files::Layout;
use anyhow::{Context, Result};
use std::env;
use std::ffi::{CString, OsStr, OsString};
use std::io;
use std::os::fd::RawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

pub const GENERATION_FD_ENV: &str = "TL_RUNTIME_GENERATION_FD";

pub fn python_search_paths(root: &Path) -> [PathBuf; 2] {
    [root.join(".agents/ops"), root.to_path_buf()]
}

pub struct PythonEnvironment([(&'static str, Option<OsString>); 11]);

impl PythonEnvironment {
    pub fn new(
        layout: &Layout,
        config: &Config,
        source_root: &Path,
        generation: Option<(&str, &str)>,
        generation_fd: Option<RawFd>,
        launch: Option<(u64, u32)>,
    ) -> Result<Self> {
        let python_path = env::join_paths(python_search_paths(source_root))?;
        Ok(Self([
            ("PYTHONPATH", Some(python_path)),
            ("PYTHONHOME", None),
            ("TL_RUNTIME_CALLER_PYTHONPATH", env::var_os("PYTHONPATH")),
            ("TL_RUNTIME_GENERATION", generation.map(|(id, _)| id.into())),
            (
                GENERATION_FD_ENV,
                generation_fd.map(|fd| fd.to_string().into()),
            ),
            (
                "TL_RUNTIME_SOURCE_SHA",
                generation.map(|(_, sha)| sha.into()),
            ),
            ("TL_RUNTIME_ROOT", Some(source_root.into())),
            ("TL_REPO_ROOT", Some(config.repo_root.as_os_str().into())),
            ("TL_RUNTIME_HOME", Some(layout.home.as_os_str().into())),
            (
                "TL_RUNTIME_LAUNCH_NS",
                launch.map(|(ns, _)| ns.to_string().into()),
            ),
            // exec keeps the PID, so the entry can tell its own launch from an
            // environment that a child inherited.
            (
                "TL_RUNTIME_LAUNCH_PID",
                launch.map(|(_, pid)| pid.to_string().into()),
            ),
        ]))
    }

    pub fn apply(&self, command: &mut Command) {
        for (key, value) in &self.0 {
            match value {
                Some(value) => command.env(key, value),
                None => command.env_remove(key),
            };
        }
    }

    pub fn exec(
        &self,
        python: &Path,
        module: &str,
        args: impl IntoIterator<Item = OsString>,
    ) -> Result<()> {
        let executable = CString::new(python.as_os_str().as_bytes())?;
        let argv = [
            python.as_os_str().to_owned(),
            "-P".into(),
            "-m".into(),
            module.into(),
        ]
        .into_iter()
        .chain(args)
        .map(|arg| CString::new(arg.as_bytes()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
        let inherited =
            env::vars_os().filter(|(key, _)| !self.0.iter().any(|(changed, _)| key == *changed));
        let replacements = self
            .0
            .iter()
            .filter_map(|(key, value)| value.clone().map(|value| ((*key).into(), value)));
        let environment = inherited
            .chain(replacements)
            .map(|(key, value)| {
                let mut pair = key;
                pair.push("=");
                pair.push(value);
                CString::new(pair.as_bytes())
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut argv_ptrs: Vec<_> = argv.iter().map(|item| item.as_ptr()).collect();
        let mut env_ptrs: Vec<_> = environment.iter().map(|item| item.as_ptr()).collect();
        argv_ptrs.push(std::ptr::null());
        env_ptrs.push(std::ptr::null());
        // SAFETY: Both pointer arrays are NUL-terminated and point to live C strings.
        // Call execve directly so ENOEXEC produces an error instead of a shell invocation.
        unsafe { libc::execve(executable.as_ptr(), argv_ptrs.as_ptr(), env_ptrs.as_ptr()) };
        Err(io::Error::last_os_error()).with_context(|| format!("exec {}", python.display()))
    }
}

pub fn monotonic_ns() -> io::Result<u64> {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes a timespec into the live, writable pointer.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64)
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn as_utf8(value: &OsStr) -> Result<&str> {
    value.to_str().context("expected UTF-8 argument")
}
