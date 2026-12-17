//! Report whether the requested CNN backend can initialize and score one grid.
use crate::cnn::Ensemble;
use crate::resources::{self, Device};
use serde::Serialize;
use std::ffi::OsString;

const USAGE: &str = "Usage: kite doctor [--device auto|cpu|cuda] [--resources 60|80|100] [--json]";

#[derive(Serialize)]
struct Report {
    version: &'static str,
    os: &'static str,
    arch: &'static str,
    requested_device: &'static str,
    selected_device: Option<&'static str>,
    cpu_budget_percent: usize,
    cpu_workers: usize,
    cuda_build_enabled: bool,
    onnx_runtime: Option<String>,
    cnn_smoke_passed: bool,
    cuda_fallback_reason: Option<String>,
    error: Option<String>,
}

fn parse(args: &[OsString]) -> Result<(resources::Options, bool), String> {
    let mut options = resources::Options::default();
    let mut json = false;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = || format!("missing value for {:?}", flag);
        match flag.to_str() {
            Some("--device") => options.device = Device::parse(args.next().ok_or_else(value)?)?,
            Some("--resources") => options.percentage = resources::parse_percentage(args.next().ok_or_else(value)?)?,
            Some("--json") => json = true,
            _ => return Err(format!("unexpected doctor option {:?}\n{USAGE}", flag)),
        }
    }
    Ok((options, json))
}

fn probe(device: Device) -> anyhow::Result<(&'static str, Option<String>)> {
    let (mut models, mut fallback) = Ensemble::load_for(device)?;
    match models.smoke_test() {
        Ok(()) => {}
        Err(err) if device == Device::Auto && models.device() == "cuda" => {
            fallback = Some(format!("CUDA scoring failed: {err:#}"));
            drop(models);
            models = Ensemble::load()?;
            models.smoke_test()?;
        }
        Err(err) => return Err(err),
    }
    Ok((models.device(), fallback))
}

pub(crate) fn run(args: &[OsString]) -> Result<(), String> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{USAGE}\nTests the three embedded CNNs with a synthetic grid. Defaults match kite dock.");
        return Ok(());
    }
    let (options, json) = parse(args)?;
    let mut report = Report {
        version: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        requested_device: options.device.name(),
        selected_device: None,
        cpu_budget_percent: options.percentage,
        cpu_workers: resources::cpu_workers(options.percentage),
        cuda_build_enabled: cfg!(feature = "cuda-cnn"),
        onnx_runtime: None,
        cnn_smoke_passed: false,
        cuda_fallback_reason: None,
        error: None,
    };
    #[cfg(feature = "cuda-cnn")]
    if options.device != Device::Cpu {
        report.onnx_runtime = Some(crate::cuda::runtime_path().display().to_string());
    }
    match probe(options.device) {
        Ok((device, fallback)) => {
            report.selected_device = Some(device);
            report.cuda_fallback_reason = fallback;
            report.cnn_smoke_passed = true;
        }
        Err(error) => report.error = Some(format!("{error:#}")),
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
    } else {
        println!("KITE Apex {}  |  {} {}\nCPU workers  {} ({}%)",
                 report.version, report.os, report.arch, report.cpu_workers, report.cpu_budget_percent);
        println!("CNN request  {}\nCNN backend  {}",
                 report.requested_device, report.selected_device.unwrap_or("unavailable"));
        if let Some(path) = &report.onnx_runtime {
            println!("ONNX Runtime {path}");
        }
        println!("CNN smoke    {}", if report.cnn_smoke_passed { "passed (3 models)" } else { "failed" });
        if let Some(reason) = &report.cuda_fallback_reason {
            println!("CUDA fallback  {reason}");
        }
        if let Some(error) = &report.error {
            println!("Diagnostic   {error}");
        }
    }
    if report.cnn_smoke_passed {
        Ok(())
    } else {
        Err("CNN check failed. Use kite doctor --device cpu to check the CPU backend.".into())
    }
}
