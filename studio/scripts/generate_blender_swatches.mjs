/**
 * Renders pre-baked 128x128 Cycles shader swatch thumbnails for all 9 KITE Studio
 * Blender-native materials into `apps/shell-tauri/public/swatches/*.png` using
 * local Blender + `kite_blender_bridge.py`.
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { BLENDER_MATERIALS } from '../packages/studio-pathtracer/src/blenderLookCatalog.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const OUT_DIR = path.join(ROOT, 'apps', 'shell-tauri', 'public', 'swatches');
const BRIDGE_PY = path.join(ROOT, 'crates', 'kite-studio-core', 'scripts', 'kite_blender_bridge.py');

function findBlenderExecutable() {
  if (process.env.BLENDER_BIN_PATH && fs.existsSync(process.env.BLENDER_BIN_PATH)) {
    return process.env.BLENDER_BIN_PATH;
  }
  const pf = path.join('C:\\Program Files', 'Blender Foundation');
  if (fs.existsSync(pf)) {
    const dirs = fs
      .readdirSync(pf)
      .filter((d) => fs.existsSync(path.join(pf, d, 'blender.exe')))
      .sort()
      .reverse();
    if (dirs.length > 0) return path.join(pf, dirs[0], 'blender.exe');
  }
  return 'blender';
}

const blenderBin = findBlenderExecutable();
fs.mkdirSync(OUT_DIR, { recursive: true });

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kite-swatches-'));
const specsPath = path.join(tmpDir, 'swatches.json');
const runnerPath = path.join(tmpDir, 'render_swatches.py');

const swatchSpecs = BLENDER_MATERIALS.map((mat) => ({
  id: mat.id,
  out_path: path.join(OUT_DIR, `${mat.id}.png`),
  recipe: {
    material_id: mat.id,
    color_source: 'solid',
    color_hex:
      mat.id === 'glossy_enamel'
        ? '#ea580c'
        : mat.id === 'soft_wax'
          ? '#f59e0b'
          : mat.id === 'brushed_metal'
            ? '#eab308'
            : mat.id === 'glow_hbond'
              ? '#0ea5e9'
              : mat.id === 'frosted_crystal' || mat.id === 'glass_reveal'
                ? '#38bdf8'
                : mat.id === 'ghost_shell'
                  ? '#0b63ce'
                  : '#94a3b8',
    ...mat.defaults,
  },
}));

fs.writeFileSync(specsPath, JSON.stringify(swatchSpecs, null, 2), 'utf8');

const pySource = `import json, math, os, sys
import bpy
from mathutils import Vector

sys.path.insert(0, ${JSON.stringify(path.dirname(BRIDGE_PY))})
import kite_blender_bridge as kb

with open(${JSON.stringify(specsPath)}, "r", encoding="utf-8") as fh:
    specs = json.load(fh)

kb.clear_startup_scene()
scene = bpy.context.scene
kb.configure_render_engine(scene, {"engine": "cycles", "device": "auto", "samples": 24, "denoise": True, "look_recipe": {"components": {"surface": {"material_id": "matte_clay", "cavity_ao": 0.35}}}})
kb.configure_world(scene, {"lighting_preset": "soft_studio", "env_intensity": 1.15, "background_hex": "#232832", "transparent_bg": False, "exposure": 1.05})
kb.configure_lights(scene, {
    "lights": [
        {"position": [8, 10, 10], "target": [0, 0, 0], "color_hex": "#ffffff", "intensity": 6.5, "width": 10, "height": 10},
        {"position": [-8, 4, 6], "target": [0, 0, 0], "color_hex": "#e0f2fe", "intensity": 3.5, "width": 10, "height": 10},
        {"position": [-4, -3, -8], "target": [0, 0, 0], "color_hex": "#fff7ed", "intensity": 5.5, "width": 8, "height": 8},
    ]
}, 6.0)
kb.configure_camera(scene, {"position": [0, 0.3, 6.2], "target": [0, 0, 0], "up": [0, 1, 0], "fov_deg": 32}, 4.0)

bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.35, location=(0, 0, 0))
sphere = bpy.context.active_object
bpy.ops.object.shade_smooth()
sphere["kite_component"] = "surface"
sphere["kite_mesh_key"] = "SwatchSphere"
sphere["kite_base_color_linear"] = [0.6, 0.7, 0.8]
sphere["kite_color_attr"] = ""

bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.42, location=(0, 0, 0))
core = bpy.context.active_object
bpy.ops.object.shade_smooth()
core["kite_component"] = "ligand"
core_mat = bpy.data.materials.new("CoreMat")
kb.ensure_node_tree(core_mat)
core_bsdf = core_mat.node_tree.nodes.get("Principled BSDF")
if core_bsdf:
    kb.set_color_input(core_bsdf, ("Base Color",), (0.95, 0.28, 0.06))
    kb.set_input(core_bsdf, ("Roughness",), 0.15)
core.data.materials.append(core_mat)

scene.render.resolution_x = 128
scene.render.resolution_y = 128
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

for item in specs:
    mat_id = item["id"]
    rec = item["recipe"]
    core.hide_render = mat_id not in ("ghost_shell", "glass_reveal", "frosted_crystal")
    if hasattr(sphere, "visible_shadow"):
        sphere.visible_shadow = bool(rec.get("shell_shadow", True))
    mat = kb.build_kite_material(sphere, "surface", rec, True)
    sphere.data.materials.clear()
    sphere.data.materials.append(mat)
    scene.render.filepath = item["out_path"]
    bpy.ops.render.render(write_still=True)
    print(f"SWATCH {mat_id} -> {item['out_path']}", flush=True)
print("SWATCHES_DONE", len(specs), flush=True)
`;

fs.writeFileSync(runnerPath, pySource, 'utf8');
console.log(`Rendering 9 Blender Cycles swatches using ${blenderBin}...`);
const res = spawnSync(
  blenderBin,
  ['--background', '--factory-startup', '--python-exit-code', '1', '--python', runnerPath],
  { stdio: 'inherit' }
);
fs.rmSync(tmpDir, { recursive: true, force: true });
if (res.status !== 0) {
  process.exit(res.status ?? 1);
}
console.log(`Generated ${swatchSpecs.length} swatches in ${OUT_DIR}`);
