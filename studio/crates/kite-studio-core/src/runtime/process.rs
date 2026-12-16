//! Supervised external process execution, Win32 Job Object cleanup, bounded I/O capture,
//! and process-wide GPU admission locking.

use std::collections::VecDeque;
use std::io::{ErrorKind, Read};
use std::process::{Child, Command, ExitStatus};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::CoreError;

/// Maximum diagnostic tail retained from subprocess stderr (64 KiB).
pub(crate) const MAX_STDERR_TAIL_BYTES: usize = 64 * 1024;

/// Maximum buffered stdout accepted from subprocesses (64 MiB).
pub(crate) const MAX_STDOUT_BYTES: usize = 64 * 1024 * 1024;

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    /// RAII Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) ensuring spawned child trees
    /// cannot survive if KITE Studio exits, cancels, or unwinds.
    pub(crate) struct JobObjectGuard {
        handle: usize,
    }

    impl JobObjectGuard {
        pub(crate) fn new_kill_on_close() -> Option<Self> {
            // SAFETY: Standard Win32 Job Object creation and limit setup with zeroed struct.
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if handle.is_null() {
                    return None;
                }
                let mut info: JobObjectExtendedLimitInformation = std::mem::zeroed();
                info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw const info).cast::<c_void>(),
                    std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                );
                if ok == 0 {
                    CloseHandle(handle);
                    return None;
                }
                Some(Self {
                    handle: handle as usize,
                })
            }
        }

        pub(crate) fn attach_child(&self, child: &Child) -> bool {
            let proc_handle = child.as_raw_handle();
            // SAFETY: Valid Job Object handle and valid live Child process handle.
            unsafe {
                AssignProcessToJobObject(self.handle as *mut c_void, proc_handle.cast::<c_void>())
                    != 0
            }
        }
    }

    impl Drop for JobObjectGuard {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: Owned Win32 handle created by CreateJobObjectW.
                unsafe {
                    CloseHandle(self.handle as *mut c_void);
                }
                self.handle = 0;
            }
        }
    }
}

#[cfg(not(windows))]
mod win_job {
    use std::process::Child;

    pub(crate) struct JobObjectGuard;

    impl JobObjectGuard {
        pub(crate) fn new_kill_on_close() -> Option<Self> {
            Some(Self)
        }

        pub(crate) fn attach_child(&self, _child: &Child) -> bool {
            true
        }
    }

    impl Drop for JobObjectGuard {
        fn drop(&mut self) {}
    }
}

pub(crate) use win_job::JobObjectGuard;

#[allow(dead_code)]
struct GpuGateState {
    busy: Mutex<bool>,
    cv: Condvar,
}

#[allow(dead_code)]
fn gpu_gate() -> &'static GpuGateState {
    static GATE: OnceLock<GpuGateState> = OnceLock::new();
    GATE.get_or_init(|| GpuGateState {
        busy: Mutex::new(false),
        cv: Condvar::new(),
    })
}

/// Process-wide mutual-exclusion permit serializing heavy CUDA workloads
/// (Apex+ diffusion, Boltz-2 GPU affinity, Tier 2 Doctor, Batch Rescore)
/// so concurrent GPU subprocesses do not exhaust workstation VRAM.
#[allow(dead_code)]
pub(crate) struct GpuAdmissionPermit {
    released: bool,
}

impl Drop for GpuAdmissionPermit {
    fn drop(&mut self) {
        if !self.released {
            let gate = gpu_gate();
            let mut guard = match gate.busy.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = false;
            gate.cv.notify_one();
            self.released = true;
        }
    }
}

/// Acquires the process-wide GPU admission lock while respecting cancellation and timeouts.
#[allow(dead_code)]
pub(crate) fn acquire_gpu_permit(
    cancel_flag: Option<&AtomicBool>,
    wait_timeout: Duration,
) -> Result<GpuAdmissionPermit, CoreError> {
    let gate = gpu_gate();
    let deadline = Instant::now() + wait_timeout.max(Duration::from_secs(1));
    let mut guard = match gate.busy.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    while *guard {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err(CoreError::ExternalBinaryFailed {
                message: "GPU execution cancelled while waiting for another CUDA job to finish"
                    .to_string(),
                detail: None,
            });
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(CoreError::ExternalBinaryFailed {
                message: "timed out waiting for another KITE GPU workload to release CUDA memory"
                    .to_string(),
                detail: None,
            });
        }
        let slice = remaining.min(Duration::from_millis(150));
        let (next_guard, _) = match gate.cv.wait_timeout(guard, slice) {
            Ok(pair) => pair,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard = next_guard;
    }
    *guard = true;
    Ok(GpuAdmissionPermit { released: false })
}

#[derive(Debug, Clone)]
pub(crate) struct SupervisedOutput {
    pub exit_code: Option<i32>,
    pub success: bool,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Rolling fixed-capacity tail buffer preserving the most recent UTF-8-friendly bytes of logs.
pub(crate) struct BoundedTailBuffer {
    max_bytes: usize,
    buf: VecDeque<u8>,
    truncated: bool,
}

impl BoundedTailBuffer {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1024),
            buf: VecDeque::with_capacity(max_bytes.min(8192)),
            truncated: false,
        }
    }

    pub(crate) fn push_slice(&mut self, bytes: &[u8]) {
        if bytes.len() >= self.max_bytes {
            self.buf.clear();
            let start = bytes.len() - self.max_bytes;
            self.buf.extend(&bytes[start..]);
            self.truncated = true;
            return;
        }
        let needed = self.buf.len() + bytes.len();
        if needed > self.max_bytes {
            let overflow = needed - self.max_bytes;
            self.buf.drain(..overflow);
            self.truncated = true;
        }
        self.buf.extend(bytes);
    }

    pub(crate) fn into_vec(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.buf.len() + if self.truncated { 32 } else { 0 });
        if self.truncated {
            out.extend_from_slice(b"...[stderr truncated]\n");
        }
        out.extend(self.buf);
        out
    }
}

/// Kills and reaps a child process so Windows handles and temporary directories unlock cleanly.
pub(crate) fn kill_and_reap_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Supervises an already-spawned `child` process with Win32 Job Object attachment, timeout/cancel
/// checks, incremental stderr line callbacks, bounded stderr tail retention, and guaranteed reaping.
pub(crate) fn supervise_child<F>(
    child: Child,
    binary_label: &str,
    timeout_secs: u64,
    cancel_flag: Option<&AtomicBool>,
    on_stderr_line: F,
) -> Result<SupervisedOutput, CoreError>
where
    F: FnMut(&str),
{
    supervise_child_with_tick(
        child,
        binary_label,
        timeout_secs,
        cancel_flag,
        on_stderr_line,
        || {},
    )
}

pub(crate) fn supervise_child_with_tick<F, T>(
    mut child: Child,
    binary_label: &str,
    timeout_secs: u64,
    cancel_flag: Option<&AtomicBool>,
    mut on_stderr_line: F,
    mut on_tick: T,
) -> Result<SupervisedOutput, CoreError>
where
    F: FnMut(&str),
    T: FnMut(),
{
    let mut job = JobObjectGuard::new_kill_on_close().inspect(|g| {
        let _ = g.attach_child(&child);
    });

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let stdout_handle = std::thread::spawn(move || -> (Vec<u8>, bool) {
        let mut out = Vec::new();
        let mut overflow = false;
        if let Some(ref mut r) = stdout_pipe {
            let mut chunk = [0u8; 8192];
            loop {
                match r.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if !overflow {
                            if out.len() + n <= MAX_STDOUT_BYTES {
                                out.extend_from_slice(&chunk[..n]);
                            } else {
                                overflow = true;
                            }
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        (out, overflow)
    });

    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
    let stderr_handle = std::thread::spawn(move || -> Vec<u8> {
        let mut tail = BoundedTailBuffer::new(MAX_STDERR_TAIL_BYTES);
        let mut line_pending = String::new();
        if let Some(ref mut r) = stderr_pipe {
            let mut chunk = [0u8; 1024];
            loop {
                match r.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        tail.push_slice(&chunk[..n]);
                        let text = String::from_utf8_lossy(&chunk[..n]);
                        for ch in text.chars() {
                            if ch == '\n' || ch == '\r' {
                                let trimmed = line_pending.trim();
                                if !trimmed.is_empty() {
                                    let _ = line_tx.send(trimmed.to_string());
                                }
                                line_pending.clear();
                            } else if line_pending.len() < 4096 {
                                line_pending.push(ch);
                            }
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            let trimmed = line_pending.trim();
            if !trimmed.is_empty() {
                let _ = line_tx.send(trimmed.to_string());
            }
        }
        tail.into_vec()
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let status: ExitStatus = loop {
        while let Ok(line) = line_rx.try_recv() {
            on_stderr_line(&line);
        }
        on_tick();
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            kill_and_reap_child(&mut child);
            drop(job.take());
            let _ = stdout_handle.join();
            let err_bytes = stderr_handle.join().unwrap_or_default();
            let stderr_tail = String::from_utf8_lossy(&err_bytes).trim().to_string();
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("{binary_label} cancelled by user"),
                detail: (!stderr_tail.is_empty()).then_some(stderr_tail),
            });
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    kill_and_reap_child(&mut child);
                    drop(job.take());
                    let _ = stdout_handle.join();
                    let err_bytes = stderr_handle.join().unwrap_or_default();
                    let stderr_tail = String::from_utf8_lossy(&err_bytes).trim().to_string();
                    return Err(CoreError::ExternalBinaryFailed {
                        message: format!("{binary_label} timed out after {timeout_secs}s"),
                        detail: (!stderr_tail.is_empty()).then_some(stderr_tail),
                    });
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                kill_and_reap_child(&mut child);
                drop(job.take());
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(CoreError::ExternalBinaryFailed {
                    message: format!("failed waiting on {binary_label}: {e}"),
                    detail: None,
                });
            }
        }
    };

    drop(job.take());
    let (stdout, stdout_overflow) = stdout_handle.join().unwrap_or_default();
    let stderr = stderr_handle.join().unwrap_or_default();
    while let Ok(line) = line_rx.try_recv() {
        on_stderr_line(&line);
    }
    if stdout_overflow {
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("{binary_label} stdout exceeded {} MiB safety cap", MAX_STDOUT_BYTES / (1024 * 1024)),
            detail: None,
        });
    }

    Ok(SupervisedOutput {
        exit_code: status.code(),
        success: status.success(),
        stdout,
        stderr,
    })
}

/// Spawns `cmd` and supervises its execution with Job Object binding, timeout/cancel checks,
/// and bounded I/O capture.
#[allow(dead_code)]
pub(crate) fn run_supervised_process<F>(
    mut cmd: Command,
    binary_label: &str,
    timeout_secs: u64,
    cancel_flag: Option<&AtomicBool>,
    on_stderr_line: F,
) -> Result<SupervisedOutput, CoreError>
where
    F: FnMut(&str),
{
    let child = cmd.spawn().map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("failed to launch `{binary_label}`: {e}"),
        detail: None,
    })?;
    supervise_child(child, binary_label, timeout_secs, cancel_flag, on_stderr_line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_job_object_and_bounded_tail_work() {
        let guard = JobObjectGuard::new_kill_on_close();
        assert!(guard.is_some(), "JobObjectGuard should initialize cleanly");

        let mut tail = BoundedTailBuffer::new(1024);
        tail.push_slice(&vec![b'a'; 1500]);
        tail.push_slice(b"FINAL_LINE");
        let bytes = tail.into_vec();
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("truncated"));
        assert!(text.ends_with("FINAL_LINE"));
    }

    #[test]
    fn gpu_admission_permit_serializes_and_supports_cancel() {
        let permit = acquire_gpu_permit(None, Duration::from_secs(2)).expect("initial permit");
        let cancel = AtomicBool::new(true);
        let err = acquire_gpu_permit(Some(&cancel), Duration::from_secs(2))
            .err()
            .expect("cancelled waiter fails cleanly");
        assert!(err.to_string().contains("cancelled"));
        drop(permit);
        let second = acquire_gpu_permit(None, Duration::from_secs(2)).expect("permit released");
        drop(second);
    }
}
