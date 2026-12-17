use anyhow::{ensure, Context, Result};
use ort::{
    execution_providers::{cuda::CuDNNConvAlgorithmSearch, CUDAExecutionProvider},
    session::Session,
    value::TensorRef,
};
use std::{env, ffi::CStr, path::PathBuf};

pub(crate) struct Models {
    sessions: Vec<Session>,
}

impl Models {
    pub(crate) fn load(names: [&str; 3], weights: [&[u8]; 3]) -> Result<Self> {
        let path = runtime_path();
        // ort's dynamic loader panics on a missing or incompatible library.
        // Keep this handle alive through initialization and check the API first.
        let library = unsafe { libloading::Library::new(&path) }
            .with_context(|| format!("loading ONNX Runtime from {}", path.display()))?;
        unsafe {
            let get_base = library.get::<unsafe extern "C" fn() -> *const ort::sys::OrtApiBase>(
                b"OrtGetApiBase",
            )?;
            let base = get_base().as_ref().context("missing ONNX Runtime API base")?;
            let version = (base.GetVersionString)();
            ensure!(!version.is_null(), "missing ONNX Runtime version");
            let version = CStr::from_ptr(version).to_str()?;
            let mut parts = version.split('.');
            let major = parts.next();
            let minor = parts.next().and_then(|n| n.parse::<u32>().ok());
            ensure!(
                major == Some("1") && minor.is_some_and(|n| n >= ort::MINOR_VERSION)
                    && !(base.GetApi)(ort::MINOR_VERSION).is_null(),
                "ONNX Runtime {version} does not support API {}",
                ort::MINOR_VERSION,
            );
        }
        ort::init_from(path.to_str().context("invalid ONNX Runtime path")?).commit()?;
        let mut sessions = Vec::with_capacity(weights.len());
        for (name, source) in names.into_iter().zip(weights) {
            let provider = CUDAExecutionProvider::default()
                .with_device_id(0)
                .with_tf32(false)
                .with_conv_algorithm_search(CuDNNConvAlgorithmSearch::Heuristic)
                .build()
                .error_on_failure();
            let session = Session::builder()?
                .with_intra_threads(1)?
                .with_config_entry("session.disable_cpu_ep_fallback", "1")?
                .with_execution_providers([provider])?
                .commit_from_memory(source)
                .with_context(|| format!("initializing CUDA model {name}"))?;
            sessions.push(session);
        }
        Ok(Self { sessions })
    }

    pub(crate) fn score(
        &mut self, shape: [usize; 5], grid: &[f32],
    ) -> Result<([f32; 3], [f32; 3])> {
        let mut scores = [0.0; 3];
        let mut affinities = [0.0; 3];
        for (index, session) in self.sessions.iter_mut().enumerate() {
            let input = TensorRef::from_array_view((shape, grid))?;
            let outputs = session.run(ort::inputs!["grid" => input])?;
            let (_, logits) = outputs.get("pose_logits")
                .context("missing CUDA pose logits")?.try_extract_tensor::<f32>()?;
            let [negative, positive] = logits else {
                anyhow::bail!("expected two CUDA pose logits");
            };
            scores[index] = crate::cnn::positive_probability(*negative, *positive)?;
            ensure!(outputs.len() == 2, "expected two CUDA model outputs");
            let (_, values) = outputs[1].try_extract_tensor::<f32>()?;
            match values {
                [value] if value.is_finite() => affinities[index] = *value,
                _ => anyhow::bail!("expected one finite CUDA affinity value"),
            }
        }
        Ok((scores, affinities))
    }
}

pub(crate) fn runtime_path() -> PathBuf {
    if let Some(path) = env::var_os("ORT_DYLIB_PATH").filter(|value| !value.is_empty()) {
        let path = PathBuf::from(path);
        return path.canonicalize().unwrap_or(path);
    }
    let filename = if cfg!(windows) { "onnxruntime.dll" } else { "libonnxruntime.so" };
    if let Ok(exe) = env::current_exe() {
        let adjacent = exe.with_file_name(filename);
        if adjacent.is_file() {
            return adjacent;
        }
    }
    PathBuf::from(filename)
}
