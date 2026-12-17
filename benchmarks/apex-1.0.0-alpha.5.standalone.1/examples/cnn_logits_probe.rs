use anyhow::Result;
use std::{fs, path::PathBuf};
use tract_onnx::prelude::*;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let grid = args.next().ok_or_else(|| anyhow::anyhow!("missing .f32 grid"))?;
    let shape = [1, 28, 48, 48, 48];
    let values = fs::read(grid)?.chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    let tensor = Tensor::from_shape(&shape, &values)?;
    for path in args {
        let mut model = tract_onnx::onnx().model_for_path(&path)?
            .with_input_fact(0, f32::fact(shape).into())?;
        let layers = std::env::var_os("KITE3_PROBE_LAYERS").map(PathBuf::from);
        if layers.is_some() {
            model = model.with_outputs_by_name([
                "/data_enc_init_pool/MaxPool",
                "/data_enc_init_conv/Conv",
            ])?;
        }
        let output = model.into_optimized()?.into_runnable()?
            .run(tvec!(tensor.clone().into()))?;
        if let Some(directory) = layers {
            use std::io::{BufWriter, Write};
            for (name, array) in ["pool", "convolution"].into_iter().zip(&output) {
                let data = array.to_plain_array_view::<f32>()?;
                let mut writer = BufWriter::new(fs::File::create(directory.join(format!("tract_{name}.f32")))?);
                for &value in data.iter() {
                    writer.write_all(&value.to_le_bytes())?;
                }
                writer.flush()?;
                println!("{name} {:?}", data.shape());
            }
            continue;
        }
        let values = output[0].to_plain_array_view::<f32>()?;
        println!("{}", serde_json::json!({
            "model": path.file_name().unwrap().to_string_lossy(),
            "logits": values.iter().copied().collect::<Vec<_>>(),
        }));
    }
    Ok(())
}
