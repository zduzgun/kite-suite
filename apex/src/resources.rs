use crate::profile::OutputPoses;
use std::ffi::OsStr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Device {
    #[default]
    Auto,
    Cpu,
    Cuda,
}

impl Device {
    pub(crate) fn parse(value: &OsStr) -> Result<Self, String> {
        match value.to_str() {
            Some("auto") => Ok(Self::Auto),
            Some("cpu") => Ok(Self::Cpu),
            Some("cuda") => Ok(Self::Cuda),
            _ => Err(format!("invalid --device value {:?}. Use auto, cpu, or cuda", value)),
        }
    }

    #[cfg(feature = "embedded-cnn")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Options {
    pub(crate) output_poses: OutputPoses,
    pub(crate) percentage: usize,
    pub(crate) device: Device,
}

impl Default for Options {
    fn default() -> Self {
        Self { output_poses: OutputPoses::default(), percentage: 80, device: Device::default() }
    }
}

pub(crate) fn parse_percentage(value: &OsStr) -> Result<usize, String> {
    match value.to_str() {
        Some("60") => Ok(60),
        Some("80") => Ok(80),
        Some("100") => Ok(100),
        _ => Err(format!("invalid --resources value {:?}. Use 60, 80, or 100", value)),
    }
}

#[cfg(feature = "embedded-cnn")]
pub(crate) fn cpu_workers(percentage: usize) -> usize {
    fn positive_env(name: &str) -> Option<usize> {
        std::env::var(name).ok()?.trim().parse().ok().filter(|&n| n > 0)
    }

    let visible = std::thread::available_parallelism().map_or(1, |count| count.get());
    let available = visible.min(positive_env("SLURM_CPUS_PER_TASK").unwrap_or(visible));
    let workers = (available * percentage / 100).max(1);
    workers.min(positive_env("RAYON_NUM_THREADS").unwrap_or(workers))
}

#[cfg(feature = "embedded-cnn")]
pub(crate) fn configure_cpu(percentage: usize) -> Result<usize, String> {
    let workers = cpu_workers(percentage);
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build_global()
        .map_err(|e| format!("unable to configure CPU workers: {e}"))?;
    Ok(workers)
}

#[cfg(feature = "embedded-cnn")]
pub(crate) fn ga_workers(cpu_workers: usize, runs: usize) -> usize {
    cpu_workers.min(runs).min(apex_ga::resolve_worker_threads(cpu_workers))
}
 