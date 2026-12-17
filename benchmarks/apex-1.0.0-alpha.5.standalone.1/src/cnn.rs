use crate::parity::{Case, Pose, Scores, MODELS};
use anyhow::{anyhow, bail, ensure, Context};
use kite3_voxel::{voxelize_into, GridAtom, CHANNELS, DIM, TOTAL_VOXELS};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};
use tract_onnx::prelude::*;

const SHAPE: [usize; 5] = [1, CHANNELS, DIM, DIM, DIM];
const MODEL_SUFFIX: &str = ".logits.opset17.onnx";
const MODEL_SHA256: [&str; 3] = [
    "ab730f132c61cf762945305af797b019eaa7af073202f3ea6c329ad0a6f1e6b1",
    "eec7cc4ae2c9634b7e84fd79d80f8f539e8cff4ddb1f5980009a26407a380209",
    "0fe69f43804d915df36d705808ee5960f92d12d7d147e5d421ed7599063a77c0",
];

fn validate_weight(index: usize, bytes: Vec<u8>, source: &str) -> TractResult<Vec<u8>> {
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == MODEL_SHA256[index],
        "CNN model SHA-256 mismatch for {source}"
    );
    Ok(bytes)
}

fn read_weights() -> TractResult<[Vec<u8>; 3]> {
    let override_dir = std::env::var_os("KITE_CNN_MODEL_DIR").filter(|s| !s.is_empty());
    #[cfg(feature = "standalone-cpu")]
    if override_dir.is_none() {
        let embedded: [&[u8]; 3] = [
            include_bytes!(concat!(env!("KITE_EMBEDDED_DATA_DIR"), "/dense_1_3.logits.opset17.onnx")),
            include_bytes!(concat!(env!("KITE_EMBEDDED_DATA_DIR"), "/dense_1_3_PT_KD_3.logits.opset17.onnx")),
            include_bytes!(concat!(env!("KITE_EMBEDDED_DATA_DIR"), "/crossdock_default2018_KD_4.logits.opset17.onnx")),
        ];
        let read = |index: usize| {
            validate_weight(index, embedded[index].to_vec(), MODELS[index])
        };
        return Ok([read(0)?, read(1)?, read(2)?]);
    }

    let directory = match override_dir {
        Some(directory) => PathBuf::from(directory),
        None => std::env::current_exe()?
            .parent()
            .context("cannot locate the executable folder")?
            .join("models"),
    };
    let read = |index: usize| -> TractResult<Vec<u8>> {
        let name = MODELS[index];
        let path = directory.join(format!("{name}{MODEL_SUFFIX}"));
        let bytes = fs::read(&path).with_context(|| {
            format!("Cannot read CNN model {}. Set KITE_CNN_MODEL_DIR to the folder containing the three ONNX models.", path.display())
        })?;
        validate_weight(index, bytes, &path.display().to_string())
    };
    Ok([read(0)?, read(1)?, read(2)?])
}

pub(crate) enum Ensemble {
    Cpu(CpuEnsemble),
    #[cfg(feature = "cuda-cnn")]
    Cuda(crate::cuda::Models),
}

pub(crate) struct CpuEnsemble([Arc<TypedRunnableModel>; 3]);

impl CpuEnsemble {
    pub(crate) fn load() -> TractResult<Self> {
        let weights = read_weights()?;
        Self::from_weights(weights.each_ref().map(Vec::as_slice))
    }

    fn from_weights(weights: [&[u8]; 3]) -> TractResult<Self> {
        let mut models = Vec::with_capacity(weights.len());
        for (name, source) in MODELS.into_iter().zip(weights) {
            let model = tract_onnx::onnx()
                .model_for_read(&mut Cursor::new(source))?
                .with_input_fact(0, f32::fact(SHAPE).into())?
                .into_optimized()?
                .into_runnable()
                .with_context(|| format!("unable to prepare model {name}"))?;
            models.push(model);
        }
        let models = models
            .try_into()
            .map_err(|_| anyhow!("expected exactly three CNN models"))?;
        Ok(Self(models))
    }
}

impl Ensemble {
    pub(crate) fn load() -> TractResult<Self> {
        CpuEnsemble::load().map(Self::Cpu)
    }

    pub(crate) fn load_for(device: crate::resources::Device) -> TractResult<(Self, Option<String>)> {
        use crate::resources::Device;
        if device == Device::Cpu {
            return Self::load().map(|models| (models, None));
        }
        #[cfg(feature = "cuda-cnn")]
        let weights = read_weights()?;
        #[cfg(feature = "cuda-cnn")]
        let weights = weights.each_ref().map(Vec::as_slice);
        #[cfg(feature = "cuda-cnn")]
        match crate::cuda::Models::load(MODELS, weights) {
            Ok(models) => return Ok((Self::Cuda(models), None)),
            Err(error) if device == Device::Cuda => return Err(error),
            Err(error) => return CpuEnsemble::from_weights(weights)
                .map(|models| (Self::Cpu(models), Some(format!("{error:#}")))),
        }
        #[cfg(not(feature = "cuda-cnn"))]
        {
            ensure!(device != Device::Cuda, "this build lacks CUDA support");
            Self::load().map(|models| (models, Some("this build lacks CUDA support".into())))
        }
    }

    pub(crate) fn device(&self) -> &'static str {
        match self {
            Self::Cpu(_) => "cpu",
            #[cfg(feature = "cuda-cnn")]
            Self::Cuda(_) => "cuda",
        }
    }

    fn score(&mut self, grid: &[f32]) -> TractResult<([f32; 3], [f32; 3])> {
        match self {
            Self::Cpu(models) => models.score(grid),
            #[cfg(feature = "cuda-cnn")]
            Self::Cuda(models) => models.score(SHAPE, grid),
        }
    }

    pub(crate) fn smoke_test(&mut self) -> TractResult<()> {
        self.score(&vec![0.0; TOTAL_VOXELS])?;
        Ok(())
    }

    pub(crate) fn score_atoms(
        &mut self, atoms: &[GridAtom], center: [f32; 3], grid: &mut [f32],
    ) -> TractResult<([f32; 3], [f32; 3])> {
        voxelize_pose(atoms, center, grid)?;
        self.score(grid)
    }
}

impl CpuEnsemble {
    fn score(&self, grid: &[f32]) -> TractResult<([f32; 3], [f32; 3])> {
        let tensor = Tensor::from_shape(&SHAPE, grid)?.into_tvalue();
        // Each model starts with read-only pooling. Cloning TValue shares
        // the grid storage, whereas cloning Tensor copies every voxel.
        let inputs = [tensor.clone(), tensor.clone(), tensor];
        let mut scores = [0.0_f32; 3];
        let mut affinities = [0.0_f32; 3];
        for (index, (model, input)) in self.0.iter().zip(inputs).enumerate() {
            let output = model.run(tvec!(input))?;
            let logits = output
                .first()
                .ok_or_else(|| anyhow!("{}: missing pose output", MODELS[index]))?
                .to_plain_array_view::<f32>()?;
            let mut values = logits.iter().copied();
            let (Some(negative), Some(positive), None) =
                (values.next(), values.next(), values.next())
            else {
                bail!("{}: expected two pose logits", MODELS[index]);
            };
            // Use pre-LogSoftmax logits from the export. One stable softmax is
            // equivalent to GNINA's normalization without an underflowing log.
            scores[index] = positive_probability(negative, positive)
                .with_context(|| format!("{}: invalid pose logits", MODELS[index]))?;
            let affinity = output
                .get(1)
                .ok_or_else(|| anyhow!("{}: missing affinity output", MODELS[index]))?
                .to_plain_array_view::<f32>()?;
            let mut values = affinity.iter().copied();
            match (values.next(), values.next()) {
                (Some(value), None) if value.is_finite() => affinities[index] = value,
                _ => bail!("{}: expected one finite affinity value", MODELS[index]),
            }
        }
        Ok((scores, affinities))
    }

    pub(crate) fn score_atoms(
        &self,
        atoms: &[GridAtom],
        center: [f32; 3],
        grid: &mut [f32],
    ) -> TractResult<([f32; 3], [f32; 3])> {
        voxelize_pose(atoms, center, grid)?;
        self.score(grid)
    }
}

fn voxelize_pose(atoms: &[GridAtom], center: [f32; 3], grid: &mut [f32]) -> TractResult<()> {
    voxelize_into(atoms, center, grid).map_err(|e| anyhow!(e))?;
    ensure!(grid.iter().all(|v| v.is_finite()), "nonfinite grid value");
    Ok(())
}

pub(crate) fn positive_probability(negative: f32, positive: f32) -> TractResult<f32> {
    let max = negative.max(positive);
    ensure!(
        max.is_finite() && !negative.is_nan() && !positive.is_nan(),
        "expected at least one finite logit and no NaN or positive infinity"
    );
    let a = gnina_cpu::reference_expf(negative - max);
    let b = gnina_cpu::reference_expf(positive - max);
    Ok(b / (a + b))
}

pub fn score_files(case_id: &str, paths: &[PathBuf]) -> TractResult<Scores> {
    ensure!(!case_id.trim().is_empty(), "empty case ID");
    let mut models = Ensemble::load()?;
    let mut ids = BTreeSet::new();
    let mut poses = Vec::with_capacity(paths.len());
    for path in paths {
        let pose_id = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.trim().is_empty())
            .ok_or_else(|| anyhow!("{}: invalid pose ID", path.display()))?;
        ensure!(ids.insert(pose_id), "duplicate pose ID {pose_id}");

        let bytes = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        ensure!(
            bytes.len() == TOTAL_VOXELS * 4,
            "{}: expected {} bytes of little-endian f32 data",
            path.display(),
            TOTAL_VOXELS * 4
        );
        let grid: Vec<_> = bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        ensure!(
            grid.iter().all(|v| v.is_finite()),
            "nonfinite grid value in {pose_id}"
        );
        let (scores, affinities_pk) = models.score(&grid)?;
        poses.push(Pose {
            pose_id: pose_id.to_owned(),
            scores,
            affinities_pk: Some(affinities_pk),
        });
    }
    Ok(Scores {
        models: MODELS.map(str::to_owned),
        cases: vec![Case {
            case_id: case_id.to_owned(),
            poses,
        }],
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TypedCase {
    case_id: String,
    poses: Vec<TypedPose>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TypedPose {
    pose_id: String,
    center: [f32; 3],
    atoms: Vec<TypedAtom>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TypedAtom {
    xyz: [f32; 3],
    channel: usize,
    radius: f32,
}

pub fn score_typed(path: &Path) -> TractResult<Scores> {
    let file = fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
    let case: TypedCase = serde_json::from_reader(std::io::BufReader::new(file))
        .with_context(|| format!("invalid typed case in {}", path.display()))?;
    ensure!(!case.case_id.trim().is_empty(), "empty case ID");
    ensure!(!case.poses.is_empty(), "no typed poses in {}", case.case_id);
    let mut models = Ensemble::load()?;
    let mut ids = BTreeSet::new();
    let mut grid = vec![0.0_f32; TOTAL_VOXELS];
    let mut poses = Vec::with_capacity(case.poses.len());
    for pose in case.poses {
        ensure!(!pose.pose_id.trim().is_empty(), "empty pose ID");
        ensure!(
            ids.insert(pose.pose_id.clone()),
            "duplicate pose ID {}",
            pose.pose_id
        );
        ensure!(
            !pose.atoms.is_empty(),
            "{} has no typed atoms",
            pose.pose_id
        );
        let atoms: Vec<_> = pose
            .atoms
            .into_iter()
            .map(|atom| GridAtom {
                xyz: atom.xyz,
                channel: atom.channel,
                radius: atom.radius,
            })
            .collect();
        let (scores, affinities_pk) = models
            .score_atoms(&atoms, pose.center, &mut grid)
            .with_context(|| format!("unable to score {}", pose.pose_id))?;
        poses.push(Pose {
            scores,
            affinities_pk: Some(affinities_pk),
            pose_id: pose.pose_id,
        });
    }
    Ok(Scores {
        models: MODELS.map(str::to_owned),
        cases: vec![Case {
            case_id: case.case_id,
            poses,
        }],
    })
}
