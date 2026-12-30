//! Runs external tools (`ffmpeg`, `pdftoppm`, `curl`, ...) on untrusted input with hard limits.
//!
//! Every child gets a deadline, a cap on what it may print, and no terminal input to wait for.

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MAX_STDERR: usize = 4 * 1024 * 1024;

pub struct Limits<'a> {
    pub timeout: Duration,
    /// The child is stopped, and the call fails, if it prints more than this.
    pub max_stdout: usize,
    /// Stop early if the client gives up.
    pub cancel: Option<&'a AtomicBool>,
}

impl Limits<'_> {
    pub fn new(timeout_secs: u64, max_stdout: usize) -> Self {
        Self { timeout: Duration::from_secs(timeout_secs), max_stdout, cancel: None }
    }
}

pub struct ToolOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl ToolOutput {
    /// Return `stdout`, or an error that says what failed without repeating the tool's own message.
    /// Those messages can contain local paths and addresses, so they go to the log only.
    pub fn require_success(self, what: &str) -> Result<Vec<u8>> {
        if self.status.success() {
            return Ok(self.stdout);
        }
        let detail = String::from_utf8_lossy(&self.stderr);
        let tail: String = detail.trim().chars().rev().take(500).collect::<Vec<_>>().into_iter().rev().collect();
        eprintln!("[glimmer-media] {what} ({}): {tail}", self.status);
        bail!("{what}")
    }
}

/// Kills and reaps the child if the caller returns early.
struct KillOnDrop(Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Run `cmd` to completion within `limits`, feeding it `stdin` if given.
pub fn run_tool(cmd: &mut Command, stdin: Option<&[u8]>, limits: &Limits) -> Result<ToolOutput> {
    let name = cmd.get_program().to_string_lossy().into_owned();
    let mut child = KillOnDrop(
        cmd.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to run {name} (is it installed?)"))?,
    );
    let input = child.0.stdin.take().zip(stdin);
    let out = child.0.stdout.take().context("child has no stdout")?;
    let err = child.0.stderr.take().context("child has no stderr")?;
    let too_long = AtomicBool::new(false);
    let deadline = Instant::now() + limits.timeout;

    std::thread::scope(|scope| {
        if let Some((mut pipe, data)) = input {
            scope.spawn(move || pipe.write_all(data));
        }
        let reader = scope.spawn(|| {
            let mut buf = Vec::new();
            let r = out.take(limits.max_stdout as u64 + 1).read_to_end(&mut buf);
            too_long.store(buf.len() > limits.max_stdout, Ordering::SeqCst);
            r.map(|_| buf)
        });
        let err_reader = scope.spawn(move || {
            let mut buf = Vec::new();
            let mut err = err;
            let _ = (&mut err).take(MAX_STDERR as u64).read_to_end(&mut buf);
            // Keep draining, so that a chatty tool doesn't block on a full pipe.
            let _ = std::io::copy(&mut err, &mut std::io::sink());
            buf
        });
        let mut pause = Duration::from_millis(1);
        let outcome = loop {
            // Never return from here: the readers only end once the child is killed.
            match child.0.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => {}
                Err(e) => break Err(format!("failed waiting for {name}: {e}")),
            }
            if too_long.load(Ordering::SeqCst) {
                break Err(format!("{name} produced more than {} bytes", limits.max_stdout));
            }
            if limits.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                break Err("request cancelled during media processing".to_string());
            }
            if Instant::now() >= deadline {
                break Err(format!("{name} took longer than {} s", limits.timeout.as_secs()));
            }
            std::thread::sleep(pause);
            pause = (pause * 2).min(Duration::from_millis(20));
        };
        // Close the pipes before joining the readers.
        let _ = child.0.kill();
        let stdout = reader.join().expect("stdout reader panicked");
        let stderr = err_reader.join().expect("stderr reader panicked");
        match outcome {
            Err(msg) => bail!(msg),
            Ok(_) if too_long.load(Ordering::SeqCst) => {
                bail!("{name} produced more than {} bytes", limits.max_stdout)
            }
            Ok(status) => Ok(ToolOutput {
                status,
                stdout: stdout.with_context(|| format!("failed reading from {name}"))?,
                stderr,
            }),
        }
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn sh(script: &str, stdin: Option<&[u8]>, limits: &Limits) -> Result<ToolOutput> {
        run_tool(Command::new("sh").args(["-c", script]), stdin, limits)
    }

    #[test]
    fn output_input_and_status_are_passed_through() {
        let out = sh("cat; echo oops >&2; exit 3", Some(b"hello"), &Limits::new(10, 100)).unwrap();
        assert_eq!((out.stdout.as_slice(), out.status.code()), (&b"hello"[..], Some(3)));
        let err = out.require_success("conversion failed").unwrap_err().to_string();
        assert_eq!(err, "conversion failed", "tool output must not reach the client");
    }

    #[test]
    fn a_tool_that_hangs_talks_too_much_or_is_cancelled_is_stopped() {
        let t0 = Instant::now();
        let mut quick = Limits::new(10, 1000);
        quick.timeout = Duration::from_millis(150);
        assert!(sh("exec sleep 30", None, &quick).err().unwrap().to_string().contains("longer than"));
        let err = sh("exec yes", None, &Limits::new(10, 1000)).err().unwrap().to_string();
        assert!(err.contains("more than 1000 bytes"), "{err}");
        let cancel = AtomicBool::new(true);
        let limits = Limits { cancel: Some(&cancel), ..Limits::new(10, 1000) };
        assert!(sh("exec sleep 30", None, &limits).err().unwrap().to_string().contains("cancelled"));
        // Waiting for input that never comes ends at once.
        assert!(sh("cat", None, &Limits::new(10, 10)).unwrap().status.success());
        assert!(t0.elapsed() < Duration::from_secs(8));
    }
}
