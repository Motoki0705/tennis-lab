use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{Read, Seek};
use std::os::unix::process::CommandExt;
use std::process::{Command, ExitStatus, Stdio};
use std::time::Duration;
use wait_timeout::ChildExt;

pub struct Captured {
    pub status: ExitStatus,
    pub stdout: File,
    pub stderr: String,
}

impl Captured {
    pub fn require_success(self, label: &str) -> Result<Self> {
        ensure!(
            self.status.success(),
            "{label}: {}: {}",
            self.status,
            self.stderr.trim()
        );
        Ok(self)
    }

    pub fn text(mut self) -> Result<String> {
        let mut output = String::new();
        self.stdout.read_to_string(&mut output)?;
        Ok(output)
    }
}

pub fn capture(command: &mut Command, label: &str, limit: Duration) -> Result<Captured> {
    // File-backed capture allows a chatty subprocess to complete without blocking on a pipe.
    let mut stdout = tempfile::tempfile()?;
    let mut stderr = tempfile::tempfile()?;
    let mut child = command
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()
        .with_context(|| format!("start {label}"))?;
    let status = match child.wait_timeout(limit) {
        Ok(Some(status)) => status,
        result => {
            // SAFETY: The child was started in its own group, with pgid equal to its PID.
            unsafe { libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL) };
            child.wait()?;
            result?;
            bail!("{label} timed out after {} seconds", limit.as_secs_f64());
        }
    };
    stdout.rewind()?;
    stderr.rewind()?;
    let mut stderr_excerpt = Vec::new();
    stderr.take(4096).read_to_end(&mut stderr_excerpt)?;
    Ok(Captured {
        status,
        stdout,
        stderr: String::from_utf8_lossy(&stderr_excerpt).into_owned(),
    })
}
