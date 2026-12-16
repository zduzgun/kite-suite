use serde::{Deserialize, Serialize};

/// Render engine target for the external Blender bridge (`Cycles` or `EEVEE`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlenderRenderEngine {
    #[default]
    Cycles,
    Eevee,
}

/// Compute device preference for Cycles rendering in external Blender.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlenderDevice {
    #[default]
    Auto,
    Gpu,
    Optix,
    Cuda,
    Cpu,
}

/// Action mode for the external Blender bridge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlenderLaunchMode {
    #[default]
    OpenRenderWindow,
    OpenViewport,
    HeadlessPng,
}

/// Projection type for synced Studio -> Blender cameras.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlenderProjectionMode {
    #[default]
    Perspective,
    Orthographic,
}

/// Output image file format produced by external headless Blender renders.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlenderOutputFormat {
    #[default]
    Png,
    Exr,
}

/// A discovered Blender executable candidate on the host system.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlenderBinaryCandidate {
    pub path: String,
    #[serde(default)]
    pub version: Option<String>,
    pub source: String,
}

/// Host discovery capabilities for external Blender (`Cycles` / `EEVEE`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlenderCapabilities {
    pub available: bool,
    #[serde(default)]
    pub resolved_path: Option<String>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub candidates: Vec<BlenderBinaryCandidate>,
    pub env_override_set: bool,
    #[serde(default)]
    pub bridge_probe: Option<serde_json::Value>,
    #[serde(default)]
    pub intro_ack_version: u32,
    #[serde(default)]
    pub bridge_script_source: Option<String>,
    #[serde(default)]
    pub bridge_script_path: Option<String>,
}

/// Inspectable metadata and source of the `Apache-2.0 OR MIT` Blender bridge script.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlenderBridgeScriptInfo {
    pub source: String,
    pub path: String,
    pub spdx_license: String,
    pub line_count: usize,
    pub content: String,
}

/// Camera pose snapshot in Studio coordinates (`Y-up`, Ångström scale) transferred to Blender.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlenderCameraSpec {
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov_deg: f64,
    #[serde(default)]
    pub projection: BlenderProjectionMode,
    #[serde(default)]
    pub ortho_scale: Option<f64>,
    #[serde(default)]
    pub dof_enabled: bool,
    #[serde(default)]
    pub dof_fstop: Option<f64>,
    #[serde(default)]
    pub dof_focus_point: Option<[f64; 3]>,
    #[serde(default)]
    pub aperture_blades: Option<u32>,
    #[serde(default)]
    pub focal_length_mm: Option<f64>,
}

impl Default for BlenderCameraSpec {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 50.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_deg: 36.0,
            projection: BlenderProjectionMode::Perspective,
            ortho_scale: None,
            dof_enabled: false,
            dof_fstop: None,
            dof_focus_point: None,
            aperture_blades: None,
            focal_length_mm: None,
        }
    }
}

/// Area light configuration in Studio coordinates transferred to Blender.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlenderLightSpec {
    pub position: [f64; 3],
    pub target: [f64; 3],
    pub color_hex: String,
    pub intensity: f64,
    pub width: f64,
    pub height: f64,
}

/// Scene, lighting, camera, and render parameters sent to the external Blender bridge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlenderSceneManifest {
    pub complex_id: String,
    pub preset_id: String,
    #[serde(default)]
    pub engine: BlenderRenderEngine,
    #[serde(default)]
    pub device: BlenderDevice,
    #[serde(default)]
    pub mode: BlenderLaunchMode,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    #[serde(default)]
    pub denoise: bool,
    #[serde(default)]
    pub transparent_bg: bool,
    pub background_hex: String,
    pub lighting_preset: String,
    pub env_intensity: f64,
    pub exposure: f64,
    #[serde(default)]
    pub camera: BlenderCameraSpec,
    #[serde(default)]
    pub lights: Vec<BlenderLightSpec>,
    #[serde(default)]
    pub blender_bin_path: Option<String>,
    #[serde(default)]
    pub output_format: BlenderOutputFormat,
    #[serde(default)]
    pub always_transparent_film: bool,
    #[serde(default)]
    pub view_transform: Option<String>,
    #[serde(default)]
    pub agx_look: Option<String>,
    #[serde(default)]
    pub look_recipe: Option<serde_json::Value>,
    #[serde(default)]
    pub render_job_tag: Option<String>,
    #[serde(default)]
    pub cycles_max_bounces: Option<u32>,
    #[serde(default)]
    pub cycles_transmission_bounces: Option<u32>,
    #[serde(default)]
    pub cycles_transparent_bounces: Option<u32>,
    #[serde(default)]
    pub cycles_adaptive_sampling: Option<bool>,
    #[serde(default)]
    pub cycles_adaptive_threshold: Option<f64>,
    #[serde(default)]
    pub denoiser: Option<String>,
    #[serde(default)]
    pub png_fast: bool,
}

impl Default for BlenderSceneManifest {
    fn default() -> Self {
        Self {
            complex_id: "2HYY".to_string(),
            preset_id: "journal_clean".to_string(),
            engine: BlenderRenderEngine::Cycles,
            device: BlenderDevice::Auto,
            mode: BlenderLaunchMode::HeadlessPng,
            width: 1920,
            height: 1080,
            samples: 64,
            denoise: true,
            transparent_bg: false,
            background_hex: "#ffffff".to_string(),
            lighting_preset: "soft_studio".to_string(),
            env_intensity: 1.0,
            exposure: 1.0,
            camera: BlenderCameraSpec::default(),
            lights: Vec::new(),
            blender_bin_path: None,
            output_format: BlenderOutputFormat::Png,
            always_transparent_film: false,
            view_transform: None,
            agx_look: None,
            look_recipe: None,
            render_job_tag: None,
            cycles_max_bounces: None,
            cycles_transmission_bounces: None,
            cycles_transparent_bounces: None,
            cycles_adaptive_sampling: None,
            cycles_adaptive_threshold: None,
            denoiser: None,
            png_fast: false,
        }
    }
}

/// Confirmation returned after staging binary `.glb` scene geometry on disk for Blender.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedBlenderScene {
    pub stage_id: String,
    pub glb_path: String,
    pub glb_bytes_len: usize,
}

/// Streaming progress update emitted during headless Blender PNG rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlenderRenderProgress {
    pub stage: String,
    pub percent: u8,
    #[serde(default)]
    pub sample: Option<u32>,
    #[serde(default)]
    pub total_samples: Option<u32>,
    pub elapsed_ms: u64,
    pub message: String,
}

/// Outcome summary returned after launching Blender or completing a headless PNG/EXR render.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlenderRenderResult {
    pub ok: bool,
    pub mode: BlenderLaunchMode,
    pub engine_used: String,
    pub blender_path: String,
    #[serde(default)]
    pub blender_version: Option<String>,
    pub elapsed_ms: u64,
    pub scene_dir: String,
    pub glb_path: String,
    #[serde(default)]
    pub blend_path: Option<String>,
    #[serde(default)]
    pub output_png_path: Option<String>,
    #[serde(default)]
    pub render_id: Option<String>,
    #[serde(default)]
    pub png_bytes_len: Option<usize>,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub stage_id: Option<String>,
    #[serde(default)]
    pub output_format: BlenderOutputFormat,
    #[serde(default)]
    pub output_exr_path: Option<String>,
    #[serde(default)]
    pub base_blend_cached: bool,
    #[serde(default)]
    pub capabilities_report: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blender_bridge_proto_types_round_trip_serde() {
        let manifest = BlenderSceneManifest {
            complex_id: "2HYY".to_string(),
            preset_id: "obsidian-gold".to_string(),
            engine: BlenderRenderEngine::Cycles,
            device: BlenderDevice::Auto,
            mode: BlenderLaunchMode::HeadlessPng,
            width: 1920,
            height: 1080,
            samples: 64,
            denoise: true,
            transparent_bg: false,
            background_hex: "#ffffff".to_string(),
            lighting_preset: "light-lab".to_string(),
            env_intensity: 1.12,
            exposure: 1.04,
            camera: BlenderCameraSpec {
                position: [12.5, 4.0, 38.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_deg: 36.0,
                projection: BlenderProjectionMode::Orthographic,
                ortho_scale: Some(28.5),
                dof_enabled: true,
                dof_fstop: Some(2.8),
                dof_focus_point: Some([1.0, -0.5, 0.25]),
                ..Default::default()
            },
            lights: vec![BlenderLightSpec {
                position: [26.0, 34.0, 32.0],
                target: [0.0, 0.0, 0.0],
                color_hex: "#ffffff".to_string(),
                intensity: 5.5,
                width: 28.0,
                height: 28.0,
            }],
            blender_bin_path: Some(
                "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe".to_string(),
            ),
            output_format: BlenderOutputFormat::Exr,
            always_transparent_film: true,
            view_transform: Some("AgX".to_string()),
            agx_look: Some("AgX - Punchy".to_string()),
            look_recipe: Some(serde_json::json!({ "schema_version": 1 })),
            render_job_tag: Some("final".to_string()),
            ..Default::default()
        };
        let json = serde_json::to_string(&manifest).expect("serialize BlenderSceneManifest");
        let rt: BlenderSceneManifest =
            serde_json::from_str(&json).expect("deserialize BlenderSceneManifest");
        assert_eq!(rt, manifest);

        let caps = BlenderCapabilities {
            available: true,
            resolved_path: Some(
                "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe".to_string(),
            ),
            version: Some("Blender 5.3.1".to_string()),
            candidates: vec![BlenderBinaryCandidate {
                path: "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe".to_string(),
                version: Some("Blender 5.3.1".to_string()),
                source: "standard".to_string(),
            }],
            env_override_set: false,
            bridge_probe: Some(serde_json::json!({ "engines": ["CYCLES", "BLENDER_EEVEE"] })),
            intro_ack_version: 1,
            bridge_script_source: Some("bundled_resource".to_string()),
            bridge_script_path: Some("resources/scripts/kite_blender_bridge.py".to_string()),
        };
        let caps_rt: BlenderCapabilities =
            serde_json::from_str(&serde_json::to_string(&caps).unwrap()).unwrap();
        assert_eq!(caps_rt, caps);

        let script_info = BlenderBridgeScriptInfo {
            source: "bundled_resource".to_string(),
            path: "resources/scripts/kite_blender_bridge.py".to_string(),
            spdx_license: "Apache-2.0 OR MIT".to_string(),
            line_count: 10,
            content: "# SPDX-License-Identifier: Apache-2.0 OR MIT\nimport bpy\n".to_string(),
        };
        let script_rt: BlenderBridgeScriptInfo =
            serde_json::from_str(&serde_json::to_string(&script_info).unwrap()).unwrap();
        assert_eq!(script_rt, script_info);

        let result = BlenderRenderResult {
            ok: true,
            mode: BlenderLaunchMode::HeadlessPng,
            engine_used: "CYCLES (OPTIX)".to_string(),
            blender_path: "blender.exe".to_string(),
            blender_version: Some("Blender 5.3.1".to_string()),
            elapsed_ms: 1420,
            scene_dir: "/tmp/kite_stage_1".to_string(),
            glb_path: "/tmp/kite_stage_1/scene.glb".to_string(),
            blend_path: Some("/tmp/kite_stage_1/renders/kite_render_1/scene.blend".to_string()),
            output_png_path: Some(
                "/tmp/kite_stage_1/renders/kite_render_1/render.png".to_string(),
            ),
            render_id: Some("kite_render_1".to_string()),
            png_bytes_len: Some(123456),
            width: 1920,
            height: 1080,
            note: None,
            stage_id: Some("kite_stage_1".to_string()),
            output_format: BlenderOutputFormat::Png,
            output_exr_path: None,
            base_blend_cached: true,
            capabilities_report: None,
        };
        let res_rt: BlenderRenderResult =
            serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();
        assert_eq!(res_rt, result);
    }
}
