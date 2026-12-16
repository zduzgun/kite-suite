# SPDX-License-Identifier: Apache-2.0 OR MIT
"""KITE Studio — External Blender Bridge (Cycles / EEVEE Native Shader & Camera Controller).

Executed only inside the user's installed Blender binary via subprocess boundaries.
Supports Blender 4.2 LTS through 5.3+ with capability probing (`--hello`),
cached `base_<ver>.blend` stage loading, 100% Blender-native Principled BSDF / Cycles
shader node trees, Å-normalized lighting, orthographic & perspective cameras with DOF
`focus_object`, and linear-friendly transparent RGBA / OpenEXR rendering.

Arm's-Length Declarative Protocol Contract (R1-R7):
- R1: No executable Python/OSL/pickle/driver code crosses the IPC boundary.
- R2: No raw `bpy` / `ShaderNode*` / RNA paths cross IPC; LookRecipe carries `{id, params}`.
- R3: No generic `bpy` RPC or shared-memory linking; standard OS pipes + files only.
- R4: Dynamic evaluation (`exec`, `eval`, `compile`, `importlib`, `__import__`) is forbidden.
- R5: Closed manifest schema; output paths stay strictly scoped inside the job directory.
- R6: Byte-identical open `Apache-2.0 OR MIT` bridge across all KITE Studio editions.
- R7: Saved `.blend` files contain pure scene/shader/camera data with zero embedded scripts/drivers/handlers.
"""

import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector


KITE_BRIDGE_VERSION = "3.0.1"


def parse_args():
    if "--" not in sys.argv:
        raise RuntimeError("Missing '-- <args>' arguments")
    idx = sys.argv.index("--")
    args = sys.argv[idx + 1 :]
    if not args:
        raise RuntimeError("Missing bridge arguments after '--'")
    return args


def to_blender(vec):
    """Converts Studio coordinates (Y-up, Å scale) to Blender coordinates (Z-up, Å scale)."""
    return Vector((float(vec[0]), -float(vec[2]), float(vec[1])))


def srgb_channel_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgb(hex_str, fallback=(1.0, 1.0, 1.0)):
    raw = str(hex_str or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return fallback
    try:
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
        return (
            srgb_channel_to_linear(r),
            srgb_channel_to_linear(g),
            srgb_channel_to_linear(b),
        )
    except Exception:
        return fallback


def ensure_node_tree(mat):
    if hasattr(mat, "use_nodes") and (mat.node_tree is None or bpy.app.version < (5, 0, 0)):
        mat.use_nodes = True
    return mat.node_tree


def find_input(node, candidates):
    if isinstance(candidates, str):
        candidates = (candidates,)
    for name in candidates:
        sock = node.inputs.get(name)
        if sock is not None:
            return sock
    return None


def set_input(node, candidates, value):
    sock = find_input(node, candidates)
    if sock is not None:
        sock.default_value = value
    return sock


def set_color_input(node, candidates, rgb):
    sock = find_input(node, candidates)
    if sock is not None:
        sock.default_value = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
    return sock


def resolve_mix_rgba_sockets(mix_node):
    fac = next(
        (s for s in mix_node.inputs if getattr(s, "identifier", "") == "Factor_Float"),
        None,
    ) or find_input(mix_node, ("Factor", "Fac"))
    in_a = next((s for s in mix_node.inputs if getattr(s, "identifier", "") == "A_Color"), None)
    in_b = next((s for s in mix_node.inputs if getattr(s, "identifier", "") == "B_Color"), None)
    if in_a is None or in_b is None:
        rgba_ins = [s for s in mix_node.inputs if getattr(s, "type", "") == "RGBA"]
        if len(rgba_ins) >= 2:
            in_a, in_b = rgba_ins[0], rgba_ins[1]
    out_res = next(
        (s for s in mix_node.outputs if getattr(s, "identifier", "") == "Result_Color"),
        None,
    )
    if out_res is None:
        rgba_outs = [s for s in mix_node.outputs if getattr(s, "type", "") == "RGBA"]
        out_res = rgba_outs[0] if rgba_outs else mix_node.outputs[2]
    return fac, in_a, in_b, out_res


def make_mix_rgba(nt, frame, blend_type, factor_val, loc):
    mix_node = nt.nodes.new("ShaderNodeMix")
    mix_node.data_type = "RGBA"
    mix_node.blend_type = blend_type
    if frame is not None:
        mix_node.parent = frame
    mix_node.location = loc
    fac, in_a, in_b, out_res = resolve_mix_rgba_sockets(mix_node)
    if fac is not None and factor_val is not None:
        fac.default_value = float(factor_val)
    return mix_node, fac, in_a, in_b, out_res


def resolve_enum_items(rna_owner, prop_name):
    try:
        prop = rna_owner.bl_rna.properties.get(prop_name)
        if prop is None:
            return []
        return [item.identifier for item in prop.enum_items]
    except Exception:
        return []


def probe_capabilities():
    scene = bpy.context.scene
    engines = resolve_enum_items(scene.render, "engine")
    if not engines:
        engines = []
        for cand in ("CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                old = scene.render.engine
                scene.render.engine = cand
                engines.append(cand)
                scene.render.engine = old
            except Exception:
                pass

    view_transforms = resolve_enum_items(scene.view_settings, "view_transform")
    looks = []
    try:
        old_vt = scene.view_settings.view_transform
        if "AgX" in view_transforms:
            scene.view_settings.view_transform = "AgX"
        looks = resolve_enum_items(scene.view_settings, "look")
        scene.view_settings.view_transform = old_vt
    except Exception:
        looks = []

    gpu_backends = []
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is not None:
        cp = prefs.preferences
        for backend in ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI"):
            try:
                cp.compute_device_type = backend
                cp.get_devices()
                matched = [d for d in cp.devices if d.type == backend]
                if matched:
                    gpu_backends.append({
                        "backend": backend,
                        "devices": [getattr(d, "name", backend) for d in matched],
                    })
            except Exception:
                continue

    temp_mat = bpy.data.materials.new("_KITE_Probe_Mat")
    nt = ensure_node_tree(temp_mat)
    nt.nodes.clear()
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    principled_sockets = [inp.name for inp in bsdf.inputs]
    bpy.data.materials.remove(temp_mat)

    return {
        "bridge_version": KITE_BRIDGE_VERSION,
        "blender_version": bpy.app.version_string,
        "version_tuple": list(bpy.app.version),
        "engines": engines,
        "gpu_backends": gpu_backends,
        "view_transforms": view_transforms,
        "agx_looks": looks,
        "principled_sockets": principled_sockets,
    }


def clear_startup_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for cam in list(bpy.data.cameras):
        if cam.users == 0:
            bpy.data.cameras.remove(cam)
    for light in list(bpy.data.lights):
        if light.users == 0:
            bpy.data.lights.remove(light)
    for mat in list(bpy.data.materials):
        if mat.users == 0:
            bpy.data.materials.remove(mat)


def infer_component_from_name(name):
    low = str(name or "").lower()
    if low.startswith("proteinsurface") or "surface" in low:
        return "surface"
    if low.startswith("proteincartoon") or "cartoon" in low or "ribbon" in low:
        return "cartoon"
    if low.startswith("pocket"):
        return "pocket"
    if low.startswith("crystalligand") or low.startswith("crystalreferenceligand"):
        return "crystalLigand"
    if low.startswith("ligand"):
        return "ligand"
    if low.startswith("hbond") or "h-bond" in low:
        return "hbonds"
    if low.startswith("metal"):
        return "metals"
    return "surface"


def capture_original_mesh_metadata(scene):
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    found_verts = False

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh = obj.data
        comp = (
            obj.get("kiteComponent")
            or mesh.get("kiteComponent")
            or infer_component_from_name(obj.name)
        )
        mesh_key = obj.get("kiteMeshKey") or mesh.get("kiteMeshKey") or obj.name
        chain_id = obj.get("kiteChain") or mesh.get("kiteChain") or ""
        elem_id = obj.get("kiteElement") or mesh.get("kiteElement") or ""

        base_rgb = (0.78, 0.82, 0.87)
        if mesh.materials and mesh.materials[0] is not None:
            src_mat = mesh.materials[0]
            if src_mat.node_tree is not None:
                bsdf = next(
                    (n for n in src_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"),
                    None,
                )
                if bsdf is not None:
                    bc = find_input(bsdf, ("Base Color",))
                    if bc is not None:
                        v = bc.default_value
                        base_rgb = (float(v[0]), float(v[1]), float(v[2]))
            else:
                dc = getattr(src_mat, "diffuse_color", None)
                if dc is not None:
                    base_rgb = (float(dc[0]), float(dc[1]), float(dc[2]))

        color_attr = ""
        if hasattr(mesh, "color_attributes") and len(mesh.color_attributes) > 0:
            color_attr = mesh.color_attributes[0].name
        elif hasattr(mesh, "vertex_colors") and len(mesh.vertex_colors) > 0:
            color_attr = mesh.vertex_colors[0].name

        obj["kite_component"] = str(comp)
        obj["kite_mesh_key"] = str(mesh_key)
        obj["kite_chain"] = str(chain_id)
        obj["kite_element"] = str(elem_id)
        obj["kite_base_color_linear"] = [base_rgb[0], base_rgb[1], base_rgb[2]]
        obj["kite_color_attr"] = str(color_attr)

        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            found_verts = True
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)

        if len(mesh.polygons) > 0:
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    radius = 24.0
    if found_verts:
        diag = (max_v - min_v).length
        radius = max(8.0, min(500.0, diag * 0.5))
    scene["kite_scene_radius"] = float(radius)
    scene["kite_base_version"] = f"{bpy.app.version[0]}.{bpy.app.version[1]}:{KITE_BRIDGE_VERSION}"
    return radius


def cmd_load_stage(glb_path, base_blend_path):
    ver_tag = f"{bpy.app.version[0]}.{bpy.app.version[1]}:{KITE_BRIDGE_VERSION}"
    if base_blend_path and os.path.isfile(base_blend_path):
        try:
            bpy.ops.wm.open_mainfile(filepath=base_blend_path)
            scene = bpy.context.scene
            has_meshes = any(o.type == "MESH" for o in bpy.data.objects)
            if has_meshes and scene.get("kite_base_version") == ver_tag:
                return scene, True
        except Exception as exc:
            print(f"KITE_BLENDER_CACHE_MISS: {exc}", flush=True)

    clear_startup_scene()
    bpy.ops.import_scene.gltf(filepath=glb_path)
    scene = bpy.context.scene
    capture_original_mesh_metadata(scene)
    if base_blend_path:
        os.makedirs(os.path.dirname(base_blend_path), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=base_blend_path)
    return scene, False


def clear_auxiliary_scene_objects(scene):
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT") or obj.name.startswith("KITE"):
            if obj.type != "MESH":
                bpy.data.objects.remove(obj, do_unlink=True)
    for cam in list(bpy.data.cameras):
        if cam.users == 0:
            bpy.data.cameras.remove(cam)
    for light in list(bpy.data.lights):
        if light.users == 0:
            bpy.data.lights.remove(light)


def build_kite_material(obj, comp_id, mat_spec, is_cycles):
    """Builds a real Blender Principled BSDF / Cycles node tree preserving scientific colors."""
    recipe_id = str(mat_spec.get("material_id") or "matte_clay")
    color_source = str(mat_spec.get("color_source") or "scene")
    solid_hex = mat_spec.get("color_hex") or "#d8e2ee"
    saturation = max(0.0, min(2.0, float(mat_spec.get("saturation", 1.0))))
    roughness = max(0.02, min(1.0, float(mat_spec.get("roughness", 0.35))))
    opacity = max(0.02, min(1.0, float(mat_spec.get("opacity", 1.0))))
    cavity_ao = max(0.0, min(1.0, float(mat_spec.get("cavity_ao", 0.25))))
    ao_dist = max(0.5, min(25.0, float(mat_spec.get("ao_distance_angstrom", 4.5))))
    ao_samples = max(4, min(32, int(mat_spec.get("ao_samples") or 16)))
    ao_shadow_hex = mat_spec.get("ao_shadow_hex")
    ao_chromatic = bool(mat_spec.get("ao_chromatic", False))
    ao_preserve_with_sss = bool(mat_spec.get("ao_preserve_with_sss", False))
    ao_ramp_lo = max(0.01, min(0.6, float(mat_spec.get("ao_ramp_lo", 0.14))))
    ao_ramp_hi = max(ao_ramp_lo + 0.08, min(0.98, float(mat_spec.get("ao_ramp_hi", 0.85))))
    ao_roughness_boost = max(0.0, min(0.35, float(mat_spec.get("ao_roughness_boost", 0.0))))

    metallic = max(0.0, min(1.0, float(mat_spec.get("metallic", 0.0))))
    ior = max(1.0, min(2.6, float(mat_spec.get("ior", 1.45))))
    spec_level = max(0.0, min(1.0, float(mat_spec.get("specular_ior_level", 0.5))))
    diffuse_roughness = max(0.0, min(1.0, float(mat_spec.get("diffuse_roughness", 0.0))))
    coat_weight = max(0.0, min(1.0, float(mat_spec.get("coat_weight", 0.0))))
    coat_rough = max(0.01, min(1.0, float(mat_spec.get("coat_roughness", 0.08))))
    sheen_weight = max(0.0, min(1.0, float(mat_spec.get("sheen_weight", 0.0))))
    sheen_roughness = max(0.05, min(1.0, float(mat_spec.get("sheen_roughness", 0.45))))
    sheen_tint_hex = mat_spec.get("sheen_tint_hex")
    thin_film_thickness = max(0.0, min(1500.0, float(mat_spec.get("thin_film_thickness", 0.0))))
    thin_film_ior = max(1.0, min(2.5, float(mat_spec.get("thin_film_ior", 1.33))))
    thin_wall = bool(mat_spec.get("thin_wall", False))
    dispersion_scale = max(0.0, min(1.0, float(mat_spec.get("dispersion_scale", 0.0))))
    dispersion_abbe = max(5.0, min(100.0, float(mat_spec.get("dispersion_abbe", 20.0))))

    anisotropic = max(0.0, min(1.0, float(mat_spec.get("anisotropic", 0.0))))
    aniso_rot = max(0.0, min(1.0, float(mat_spec.get("anisotropic_rotation", 0.0))))
    sss_weight = max(0.0, min(1.0, float(mat_spec.get("sss_weight", 0.0))))
    sss_scale = max(0.05, min(12.0, float(mat_spec.get("sss_depth_angstrom", 1.8))))
    sss_radius = mat_spec.get("sss_radius") or [1.0, 0.38, 0.24]
    sss_method_raw = str(mat_spec.get("sss_method") or "RANDOM_WALK").upper()
    sss_method = (
        sss_method_raw
        if sss_method_raw in ("RANDOM_WALK", "RANDOM_WALK_SKIN", "BURLEY")
        else "RANDOM_WALK"
    )
    sss_anisotropy = max(-0.5, min(0.9, float(mat_spec.get("sss_anisotropy", 0.65))))
    sss_ior = max(1.01, min(2.4, float(mat_spec.get("sss_ior", ior))))
    eff_cavity_ao = (
        cavity_ao
        if (ao_preserve_with_sss or ao_shadow_hex)
        else cavity_ao * (max(0.0, 1.0 - sss_weight * 0.92) if is_cycles else 1.0)
    )
    transmission = max(0.0, min(1.0, float(mat_spec.get("transmission_weight", 0.0))))
    vol_density = max(0.0, min(2.0, float(mat_spec.get("volume_density", 0.0))))
    vol_color = hex_to_linear_rgb(mat_spec.get("volume_color_hex") or "#b7e4ff")

    pointiness_strength = max(0.0, min(1.0, float(mat_spec.get("pointiness_strength", 0.0))))
    pointiness_tint_hex = mat_spec.get("pointiness_tint_hex")
    inside_ao_strength = max(0.0, min(1.0, float(mat_spec.get("inside_ao_strength", 0.0))))
    inside_ao_tint_hex = mat_spec.get("inside_ao_tint_hex")
    inside_ao_dist = max(0.5, min(18.0, float(mat_spec.get("inside_ao_distance", 3.2))))
    fresnel_rim_strength = max(0.0, min(1.0, float(mat_spec.get("fresnel_rim_strength", 0.0))))
    fresnel_rim_power = max(0.8, min(5.0, float(mat_spec.get("fresnel_rim_power", 2.4))))
    fresnel_rim_hex = mat_spec.get("fresnel_rim_hex")

    roughness_var = max(0.0, min(0.4, float(mat_spec.get("roughness_variation", 0.0))))
    roughness_scale = max(0.1, min(50.0, float(mat_spec.get("roughness_scale", 2.0))))
    bump_type = str(mat_spec.get("bump_type") or "noise").lower()
    bump_strength = max(0.0, min(1.0, float(mat_spec.get("bump_strength", 0.0))))
    bump_scale = max(0.1, min(50.0, float(mat_spec.get("bump_scale", 3.5))))
    bump_distance = max(0.005, min(0.5, float(mat_spec.get("bump_distance", 0.06))))

    emission_strength = max(0.0, min(30.0, float(mat_spec.get("emission_strength", 0.0))))
    emission_tint = mat_spec.get("emission_color_hex")
    ember_core_hex = mat_spec.get("ember_core_hex")
    ember_power = max(0.5, min(5.0, float(mat_spec.get("ember_power", 1.8))))
    outline_hex = mat_spec.get("outline_hex") or "#161e2b"
    outline_threshold = max(0.45, min(0.85, float(mat_spec.get("outline_threshold", 0.66))))
    goodsell_emission_mix = max(0.0, min(1.0, float(mat_spec.get("goodsell_emission_mix", 0.55))))
    sea_glass_center_clear = max(0.25, min(0.95, float(mat_spec.get("sea_glass_center_clear", 0.80))))
    sea_glass_edge_mix = max(0.2, min(1.0, float(mat_spec.get("sea_glass_edge_mix", 0.88))))
    sea_glass_facing_blend = max(0.15, min(0.75, float(mat_spec.get("sea_glass_facing_blend", 0.42))))

    rim_power = max(0.5, min(6.0, float(mat_spec.get("ghost_rim_power", 2.2))))
    true_refraction = bool(mat_spec.get("true_refraction", False))

    mesh_key = str(obj.get("kite_mesh_key") or obj.name)
    safe_obj = "".join(ch if (ch.isalnum() or ch in "_.-") else "_" for ch in str(obj.name))
    mat_name = f"KITE_{comp_id}_{safe_obj}_{recipe_id}"
    old_mat = bpy.data.materials.get(mat_name)
    if old_mat is not None:
        bpy.data.materials.remove(old_mat)

    mat = bpy.data.materials.new(name=mat_name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    frame = nt.nodes.new("NodeFrame")
    frame.label = f"KITE · {comp_id} ({recipe_id})"

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (760, 0)
    out_node.parent = frame

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    bsdf.parent = frame

    # 1. Resolve scientific Base Color source without double-gamma on glTF COLOR_0
    color_attr = str(obj.get("kite_color_attr") or "")
    saved_rgb = obj.get("kite_base_color_linear")
    base_rgb = (
        (float(saved_rgb[0]), float(saved_rgb[1]), float(saved_rgb[2]))
        if saved_rgb and len(saved_rgb) >= 3
        else (0.78, 0.82, 0.87)
    )

    color_out = None
    if color_source == "scene" and color_attr:
        attr_node = nt.nodes.new("ShaderNodeAttribute")
        attr_node.attribute_name = color_attr
        attr_node.location = (-780, 160)
        attr_node.parent = frame
        color_out = attr_node.outputs.get("Color")
    else:
        rgb_node = nt.nodes.new("ShaderNodeRGB")
        rgb_node.location = (-780, 160)
        rgb_node.parent = frame
        use_rgb = base_rgb if color_source == "scene" else hex_to_linear_rgb(solid_hex)
        rgb_node.outputs[0].default_value = (use_rgb[0], use_rgb[1], use_rgb[2], 1.0)
        color_out = rgb_node.outputs[0]

    # 2. Saturation / Value control
    hsv_node = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_node.location = (-560, 160)
    hsv_node.parent = frame
    hsv_node.inputs["Saturation"].default_value = saturation
    nt.links.new(color_out, hsv_node.inputs["Color"])
    albedo_out = hsv_node.outputs["Color"]

    # 3. Chromatic / Sculpted Cavity Ambient Occlusion
    ao_node = None
    if eff_cavity_ao > 0.005 and recipe_id not in ("ghost_shell", "glow_hbond", "vellum_veil", "sea_glass"):
        ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_node.samples = ao_samples
        ao_node.only_local = False
        ao_node.inside = False
        ao_node.location = (-560, -80)
        ao_node.parent = frame
        ao_node.inputs["Distance"].default_value = ao_dist

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-360, -80)
        ramp.parent = frame
        ramp.color_ramp.interpolation = "EASE"
        ramp.color_ramp.elements[0].position = ao_ramp_lo
        ramp.color_ramp.elements[1].position = ao_ramp_hi

        if ao_shadow_hex:
            ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(ao_node.outputs["AO"], ramp.inputs["Fac"])

            shadow_rgb = hex_to_linear_rgb(ao_shadow_hex)
            shadow_node = nt.nodes.new("ShaderNodeRGB")
            shadow_node.location = (-360, 40)
            shadow_node.parent = frame
            shadow_node.outputs[0].default_value = (shadow_rgb[0], shadow_rgb[1], shadow_rgb[2], 1.0)

            ao_weight = nt.nodes.new("ShaderNodeMapRange")
            ao_weight.clamp = True
            ao_weight.location = (-170, -80)
            ao_weight.parent = frame
            ao_weight.inputs["From Min"].default_value = 0.0
            ao_weight.inputs["From Max"].default_value = 1.0
            ao_weight.inputs["To Min"].default_value = max(0.0, 1.0 - eff_cavity_ao)
            ao_weight.inputs["To Max"].default_value = 1.0
            nt.links.new(ramp.outputs["Color"], ao_weight.inputs["Value"])

            _m, fac_in, in_a, in_b, out_res = make_mix_rgba(nt, frame, "MIX", 1.0, (20, 120))
            nt.links.new(ao_weight.outputs["Result"], fac_in)
            nt.links.new(shadow_node.outputs[0], in_a)
            nt.links.new(albedo_out, in_b)
            albedo_out = out_res
        elif ao_chromatic:
            ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(ao_node.outputs["AO"], ramp.inputs["Fac"])

            sh_hsv = nt.nodes.new("ShaderNodeHueSaturation")
            sh_hsv.location = (-360, 40)
            sh_hsv.parent = frame
            sh_hsv.inputs["Hue"].default_value = 0.482
            sh_hsv.inputs["Saturation"].default_value = 1.32
            sh_hsv.inputs["Value"].default_value = max(0.18, 1.0 - eff_cavity_ao * 0.72)
            nt.links.new(albedo_out, sh_hsv.inputs["Color"])

            _m, fac_in, in_a, in_b, out_res = make_mix_rgba(nt, frame, "MIX", 1.0, (20, 120))
            nt.links.new(ramp.outputs["Color"], fac_in)
            nt.links.new(sh_hsv.outputs["Color"], in_a)
            nt.links.new(albedo_out, in_b)
            albedo_out = out_res
        else:
            dark_col = max(0.24, 1.0 - eff_cavity_ao * 0.62)
            ramp.color_ramp.elements[0].color = (dark_col, dark_col, dark_col, 1.0)
            ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(ao_node.outputs["AO"], ramp.inputs["Fac"])

            _m, _fac, in_a, in_b, out_res = make_mix_rgba(
                nt, frame, "MULTIPLY", min(1.0, eff_cavity_ao), (20, 120)
            )
            nt.links.new(albedo_out, in_a)
            nt.links.new(ramp.outputs["Color"], in_b)
            albedo_out = out_res

    # 3b. Convex Ridge Pointiness Modulation
    if pointiness_strength > 0.005:
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        geom.location = (-340, 260)
        geom.parent = frame
        pt_ramp = nt.nodes.new("ShaderNodeValToRGB")
        pt_ramp.location = (-160, 260)
        pt_ramp.parent = frame
        pt_ramp.color_ramp.interpolation = "EASE"
        pt_ramp.color_ramp.elements[0].position = 0.49
        pt_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        pt_ramp.color_ramp.elements[1].position = 0.56
        pt_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(geom.outputs["Pointiness"], pt_ramp.inputs["Fac"])

        pt_mul = nt.nodes.new("ShaderNodeMath")
        pt_mul.operation = "MULTIPLY"
        pt_mul.use_clamp = True
        pt_mul.location = (20, 260)
        pt_mul.parent = frame
        pt_mul.inputs[1].default_value = pointiness_strength
        nt.links.new(pt_ramp.outputs["Color"], pt_mul.inputs[0])

        pt_rgb = hex_to_linear_rgb(pointiness_tint_hex) if pointiness_tint_hex else (0.94, 0.94, 0.92)
        _m, fac_in, in_a, in_b, out_res = make_mix_rgba(nt, frame, "SCREEN", 0.0, (160, 210))
        nt.links.new(pt_mul.outputs["Value"], fac_in)
        nt.links.new(albedo_out, in_a)
        in_b.default_value = (pt_rgb[0], pt_rgb[1], pt_rgb[2], 1.0)
        albedo_out = out_res

    # 3c. Backlit Thin-Edge Inside AO Glow (thick core stays dark/rich; thin margins lift warmly)
    if inside_ao_strength > 0.005 and is_cycles:
        ao_in = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_in.samples = 12
        ao_in.only_local = False
        ao_in.inside = True
        ao_in.location = (-340, 380)
        ao_in.parent = frame
        ao_in.inputs["Distance"].default_value = inside_ao_dist

        in_ramp = nt.nodes.new("ShaderNodeValToRGB")
        in_ramp.location = (-160, 380)
        in_ramp.parent = frame
        in_ramp.color_ramp.interpolation = "EASE"
        in_ramp.color_ramp.elements[0].position = 0.14
        in_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        in_ramp.color_ramp.elements[1].position = 0.78
        in_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(ao_in.outputs["AO"], in_ramp.inputs["Fac"])

        in_mul = nt.nodes.new("ShaderNodeMath")
        in_mul.operation = "MULTIPLY"
        in_mul.use_clamp = True
        in_mul.location = (20, 380)
        in_mul.parent = frame
        in_mul.inputs[1].default_value = inside_ao_strength
        nt.links.new(in_ramp.outputs["Color"], in_mul.inputs[0])

        in_rgb = hex_to_linear_rgb(inside_ao_tint_hex) if inside_ao_tint_hex else (1.0, 0.86, 0.72)
        _m, fac_in, in_a, in_b, out_res = make_mix_rgba(nt, frame, "MIX", 0.0, (190, 300))
        nt.links.new(in_mul.outputs["Value"], fac_in)
        nt.links.new(albedo_out, in_a)
        in_b.default_value = (in_rgb[0], in_rgb[1], in_rgb[2], 1.0)
        albedo_out = out_res

    # 3d. Grazing Fresnel Velvet Rim Tint
    if fresnel_rim_strength > 0.005:
        fr_lw = nt.nodes.new("ShaderNodeLayerWeight")
        fr_lw.location = (-160, 480)
        fr_lw.parent = frame
        fr_lw.inputs["Blend"].default_value = 0.35

        fr_pw = nt.nodes.new("ShaderNodeMath")
        fr_pw.operation = "POWER"
        fr_pw.use_clamp = True
        fr_pw.location = (-20, 480)
        fr_pw.parent = frame
        fr_pw.inputs[1].default_value = fresnel_rim_power
        nt.links.new(fr_lw.outputs["Facing"], fr_pw.inputs[0])

        fr_mul = nt.nodes.new("ShaderNodeMath")
        fr_mul.operation = "MULTIPLY"
        fr_mul.use_clamp = True
        fr_mul.location = (110, 480)
        fr_mul.parent = frame
        fr_mul.inputs[1].default_value = fresnel_rim_strength
        nt.links.new(fr_pw.outputs["Value"], fr_mul.inputs[0])

        fr_rgb = hex_to_linear_rgb(fresnel_rim_hex) if fresnel_rim_hex else (0.95, 0.96, 0.98)
        _m, fac_in, in_a, in_b, out_res = make_mix_rgba(nt, frame, "MIX", 0.0, (240, 390))
        nt.links.new(fr_mul.outputs["Value"], fac_in)
        nt.links.new(albedo_out, in_a)
        in_b.default_value = (fr_rgb[0], fr_rgb[1], fr_rgb[2], 1.0)
        albedo_out = out_res

    nt.links.new(albedo_out, find_input(bsdf, ("Base Color",)))

    # 4. Shared Object Coordinates for Procedural Micro-Roughness & Multi-Type Micro-Bump
    tex_coord = None
    if roughness_var > 0.005 or bump_strength > 0.005:
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        tex_coord.location = (-780, -340)
        tex_coord.parent = frame

    if roughness_var > 0.005:
        r_noise = nt.nodes.new("ShaderNodeTexNoise")
        r_noise.location = (-560, -240)
        r_noise.parent = frame
        r_noise.inputs["Scale"].default_value = max(0.2, 2.2 / roughness_scale)
        r_noise.inputs["Detail"].default_value = 6.0
        r_noise.inputs["Roughness"].default_value = 0.62
        nt.links.new(tex_coord.outputs["Object"], r_noise.inputs["Vector"])

        r_map = nt.nodes.new("ShaderNodeMapRange")
        r_map.clamp = True
        r_map.location = (-360, -240)
        r_map.parent = frame
        r_map.inputs["From Min"].default_value = 0.25
        r_map.inputs["From Max"].default_value = 0.75
        r_map.inputs["To Min"].default_value = max(0.03, roughness - roughness_var)
        r_map.inputs["To Max"].default_value = min(0.98, roughness + roughness_var)
        nt.links.new(r_noise.outputs["Fac"], r_map.inputs["Value"])

        if ao_node is not None and ao_roughness_boost > 0.005:
            ao_inv = nt.nodes.new("ShaderNodeMath")
            ao_inv.operation = "SUBTRACT"
            ao_inv.use_clamp = True
            ao_inv.location = (-160, -240)
            ao_inv.parent = frame
            ao_inv.inputs[0].default_value = 1.0
            nt.links.new(ao_node.outputs["AO"], ao_inv.inputs[1])

            ao_rm = nt.nodes.new("ShaderNodeMath")
            ao_rm.operation = "MULTIPLY_ADD"
            ao_rm.use_clamp = True
            ao_rm.location = (20, -240)
            ao_rm.parent = frame
            nt.links.new(ao_inv.outputs["Value"], ao_rm.inputs[0])
            ao_rm.inputs[1].default_value = ao_roughness_boost
            nt.links.new(r_map.outputs["Result"], ao_rm.inputs[2])
            nt.links.new(ao_rm.outputs["Value"], find_input(bsdf, ("Roughness",)))
        else:
            nt.links.new(r_map.outputs["Result"], find_input(bsdf, ("Roughness",)))
    else:
        set_input(bsdf, ("Roughness",), roughness)

    if bump_strength > 0.005:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (-80, -380)
        bump.parent = frame
        bump.inputs["Distance"].default_value = bump_distance
        set_input(bump, ("Filter Width",), 0.15)

        if bump_type == "brushed":
            b_map = nt.nodes.new("ShaderNodeMapping")
            b_map.location = (-580, -400)
            b_map.parent = frame
            b_map.inputs["Scale"].default_value = (1.0, 1.0, 10.0)
            nt.links.new(tex_coord.outputs["Object"], b_map.inputs["Vector"])

            b_noise = nt.nodes.new("ShaderNodeTexNoise")
            b_noise.location = (-360, -400)
            b_noise.parent = frame
            b_noise.inputs["Scale"].default_value = max(0.5, 4.8 / bump_scale)
            b_noise.inputs["Detail"].default_value = 6.0
            b_noise.inputs["Roughness"].default_value = 0.55
            nt.links.new(b_map.outputs["Vector"], b_noise.inputs["Vector"])
            nt.links.new(b_noise.outputs["Fac"], bump.inputs["Height"])
            bump.inputs["Strength"].default_value = bump_strength * 0.45
        elif bump_type == "voronoi":
            b_vor = nt.nodes.new("ShaderNodeTexVoronoi")
            b_vor.feature = "SMOOTH_F1"
            b_vor.location = (-560, -380)
            b_vor.parent = frame
            b_vor.inputs["Scale"].default_value = max(0.5, 3.2 / bump_scale)
            nt.links.new(tex_coord.outputs["Object"], b_vor.inputs["Vector"])

            b_noise = nt.nodes.new("ShaderNodeTexNoise")
            b_noise.location = (-560, -560)
            b_noise.parent = frame
            b_noise.inputs["Scale"].default_value = max(0.5, 6.0 / bump_scale)
            b_noise.inputs["Detail"].default_value = 6.0
            nt.links.new(tex_coord.outputs["Object"], b_noise.inputs["Vector"])

            b_mix = nt.nodes.new("ShaderNodeMix")
            b_mix.data_type = "FLOAT"
            b_mix.location = (-300, -420)
            b_mix.parent = frame
            b_mix.inputs[0].default_value = 0.48
            nt.links.new(b_vor.outputs["Distance"], b_mix.inputs[2])
            nt.links.new(b_noise.outputs["Fac"], b_mix.inputs[3])
            nt.links.new(b_mix.outputs[0], bump.inputs["Height"])
            bump.inputs["Strength"].default_value = bump_strength * 0.6
        elif bump_type == "mineral":
            b_noise = nt.nodes.new("ShaderNodeTexNoise")
            b_noise.location = (-380, -380)
            b_noise.parent = frame
            b_noise.inputs["Scale"].default_value = max(0.4, 4.2 / bump_scale)
            b_noise.inputs["Detail"].default_value = 8.0
            b_noise.inputs["Roughness"].default_value = 0.65
            nt.links.new(tex_coord.outputs["Object"], b_noise.inputs["Vector"])
            nt.links.new(b_noise.outputs["Fac"], bump.inputs["Height"])
            bump.inputs["Strength"].default_value = bump_strength * 0.75
        else:
            b_noise = nt.nodes.new("ShaderNodeTexNoise")
            b_noise.location = (-380, -380)
            b_noise.parent = frame
            b_noise.inputs["Scale"].default_value = max(0.2, 2.0 / bump_scale)
            b_noise.inputs["Detail"].default_value = 4.0
            b_noise.inputs["Roughness"].default_value = 0.55
            nt.links.new(tex_coord.outputs["Object"], b_noise.inputs["Vector"])
            nt.links.new(b_noise.outputs["Fac"], bump.inputs["Height"])
            bump.inputs["Strength"].default_value = bump_strength * 0.35

        norm_in = find_input(bsdf, ("Normal",))
        if norm_in is not None:
            nt.links.new(bump.outputs["Normal"], norm_in)

    # 5. Populate Principled BSDF v2 sockets safely by name
    set_input(bsdf, ("Metallic",), metallic)
    eff_ior = ior
    if recipe_id == "glass_reveal" and not true_refraction:
        eff_ior = max(1.0, min(1.05, ior if ior <= 1.08 else 1.03))
    elif recipe_id == "sea_glass":
        eff_ior = max(1.05, min(1.24, ior))
    elif recipe_id == "vellum_veil":
        eff_ior = 1.0
    set_input(bsdf, ("IOR",), eff_ior)
    set_input(bsdf, ("Specular IOR Level", "Specular"), spec_level)
    set_input(bsdf, ("Diffuse Roughness",), diffuse_roughness)
    set_input(bsdf, ("Coat Weight", "Clearcoat"), coat_weight)
    set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), coat_rough)
    set_input(bsdf, ("Sheen Weight", "Sheen"), sheen_weight)
    set_input(bsdf, ("Sheen Roughness",), sheen_roughness)
    if sheen_tint_hex:
        set_color_input(bsdf, ("Sheen Tint",), hex_to_linear_rgb(sheen_tint_hex))
    if thin_film_thickness > 0.5:
        set_input(bsdf, ("Thin Film Thickness",), thin_film_thickness)
        set_input(bsdf, ("Thin Film IOR",), thin_film_ior)
    if thin_wall:
        set_input(bsdf, ("Thin Wall",), True)
    if dispersion_scale > 0.005:
        set_input(bsdf, ("Transmission Dispersion Scale",), dispersion_scale)
        set_input(bsdf, ("Transmission Dispersion Abbe Number",), dispersion_abbe)
    set_input(bsdf, ("Anisotropic",), anisotropic)
    set_input(bsdf, ("Anisotropic Rotation",), aniso_rot)

    if sss_weight > 0.005:
        set_input(bsdf, ("Subsurface Weight", "Subsurface"), sss_weight)
        set_input(bsdf, ("Subsurface Scale",), sss_scale)
        set_input(bsdf, ("Subsurface Anisotropy",), sss_anisotropy)
        set_input(bsdf, ("Subsurface IOR",), sss_ior)
        if hasattr(bsdf, "subsurface_method"):
            try:
                bsdf.subsurface_method = sss_method
            except Exception:
                try:
                    bsdf.subsurface_method = "RANDOM_WALK"
                except Exception:
                    pass
        if isinstance(sss_radius, (list, tuple)) and len(sss_radius) >= 3:
            set_input(
                bsdf,
                ("Subsurface Radius",),
                (float(sss_radius[0]), float(sss_radius[1]), float(sss_radius[2])),
            )

    if recipe_id == "sea_glass":
        trans_val = max(0.82, min(1.0, transmission if transmission > 0.05 else 0.92))
        set_input(bsdf, ("Transmission Weight", "Transmission"), trans_val)
        set_input(bsdf, ("Alpha",), 1.0)
        if vol_density > 0.005 and is_cycles:
            vol_abs = nt.nodes.new("ShaderNodeVolumeAbsorption")
            vol_abs.location = (320, -280)
            vol_abs.parent = frame
            vol_abs.inputs["Color"].default_value = (vol_color[0], vol_color[1], vol_color[2], 1.0)
            vol_abs.inputs["Density"].default_value = vol_density * 0.055

            vol_sca = nt.nodes.new("ShaderNodeVolumeScatter")
            vol_sca.location = (320, -440)
            vol_sca.parent = frame
            vol_sca.inputs["Color"].default_value = (
                min(1.0, vol_color[0] * 0.6 + 0.4),
                min(1.0, vol_color[1] * 0.6 + 0.4),
                min(1.0, vol_color[2] * 0.6 + 0.4),
                1.0,
            )
            vol_sca.inputs["Density"].default_value = vol_density * 0.032
            set_input(vol_sca, ("Anisotropy",), 0.45)

            vol_add = nt.nodes.new("ShaderNodeAddShader")
            vol_add.location = (540, -340)
            vol_add.parent = frame
            nt.links.new(vol_abs.outputs["Volume"], vol_add.inputs[0])
            nt.links.new(vol_sca.outputs["Volume"], vol_add.inputs[1])
            nt.links.new(vol_add.outputs["Shader"], out_node.inputs["Volume"])

        sg_lw = nt.nodes.new("ShaderNodeLayerWeight")
        sg_lw.location = (-80, 290)
        sg_lw.parent = frame
        sg_lw.inputs["Blend"].default_value = sea_glass_facing_blend

        sg_ramp = nt.nodes.new("ShaderNodeValToRGB")
        sg_ramp.location = (110, 290)
        sg_ramp.parent = frame
        sg_ramp.color_ramp.interpolation = "EASE"
        lo_glass = max(0.05, min(0.75, 1.0 - sea_glass_center_clear))
        sg_ramp.color_ramp.elements[0].position = 0.05
        sg_ramp.color_ramp.elements[0].color = (lo_glass, lo_glass, lo_glass, 1.0)
        sg_ramp.color_ramp.elements[1].position = 0.88
        sg_ramp.color_ramp.elements[1].color = (sea_glass_edge_mix, sea_glass_edge_mix, sea_glass_edge_mix, 1.0)
        nt.links.new(sg_lw.outputs["Facing"], sg_ramp.inputs["Fac"])

        transp_core = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp_core.location = (320, 200)
        transp_core.parent = frame
        transp_core.inputs["Color"].default_value = (
            0.94 + 0.06 * base_rgb[0],
            0.94 + 0.06 * base_rgb[1],
            0.94 + 0.06 * base_rgb[2],
            1.0,
        )

        mix_face = nt.nodes.new("ShaderNodeMixShader")
        mix_face.location = (520, 140)
        mix_face.parent = frame
        nt.links.new(sg_ramp.outputs["Color"], mix_face.inputs["Fac"])
        nt.links.new(transp_core.outputs["BSDF"], mix_face.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], mix_face.inputs[2])

        if is_cycles:
            lp_sg = nt.nodes.new("ShaderNodeLightPath")
            lp_sg.location = (320, 380)
            lp_sg.parent = frame

            ray_max = nt.nodes.new("ShaderNodeMath")
            ray_max.operation = "MAXIMUM"
            ray_max.location = (520, 320)
            ray_max.parent = frame
            nt.links.new(lp_sg.outputs["Is Shadow Ray"], ray_max.inputs[0])
            nt.links.new(lp_sg.outputs["Is Diffuse Ray"], ray_max.inputs[1])

            transp_sh = nt.nodes.new("ShaderNodeBsdfTransparent")
            transp_sh.location = (520, 230)
            transp_sh.parent = frame
            transp_sh.inputs["Color"].default_value = (
                0.93 + 0.06 * vol_color[0],
                0.93 + 0.06 * vol_color[1],
                0.93 + 0.06 * vol_color[2],
                1.0,
            )

            mix_ray = nt.nodes.new("ShaderNodeMixShader")
            mix_ray.location = (660, 120)
            mix_ray.parent = frame
            nt.links.new(ray_max.outputs["Value"], mix_ray.inputs["Fac"])
            nt.links.new(mix_face.outputs["Shader"], mix_ray.inputs[1])
            nt.links.new(transp_sh.outputs["BSDF"], mix_ray.inputs[2])
            nt.links.new(mix_ray.outputs["Shader"], out_node.inputs["Surface"])
        else:
            nt.links.new(mix_face.outputs["Shader"], out_node.inputs["Surface"])
        return mat
    elif recipe_id == "vellum_veil":
        set_input(bsdf, ("Transmission Weight", "Transmission"), 0.0)
        set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.0)
        set_input(bsdf, ("Diffuse Roughness",), max(0.45, diffuse_roughness))

        vv_lw = nt.nodes.new("ShaderNodeLayerWeight")
        vv_lw.location = (-80, 280)
        vv_lw.parent = frame
        vv_lw.inputs["Blend"].default_value = 0.30

        vv_pw = nt.nodes.new("ShaderNodeMath")
        vv_pw.operation = "POWER"
        vv_pw.use_clamp = True
        vv_pw.location = (110, 280)
        vv_pw.parent = frame
        vv_pw.inputs[1].default_value = rim_power
        nt.links.new(vv_lw.outputs["Facing"], vv_pw.inputs[0])

        vv_mul = nt.nodes.new("ShaderNodeMath")
        vv_mul.operation = "MULTIPLY"
        vv_mul.use_clamp = True
        vv_mul.location = (300, 280)
        vv_mul.parent = frame
        vv_mul.inputs[1].default_value = max(0.1, min(1.0, opacity))
        nt.links.new(vv_pw.outputs["Value"], vv_mul.inputs[0])

        vv_tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        vv_tr.location = (320, 170)
        vv_tr.parent = frame

        vv_mix = nt.nodes.new("ShaderNodeMixShader")
        vv_mix.location = (540, 120)
        vv_mix.parent = frame
        nt.links.new(vv_mul.outputs["Value"], vv_mix.inputs["Fac"])
        nt.links.new(vv_tr.outputs["BSDF"], vv_mix.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], vv_mix.inputs[2])
        nt.links.new(vv_mix.outputs["Shader"], out_node.inputs["Surface"])
        return mat
    elif recipe_id == "goodsell_ink":
        gs_lw = nt.nodes.new("ShaderNodeLayerWeight")
        gs_lw.location = (60, 280)
        gs_lw.parent = frame
        gs_lw.inputs["Blend"].default_value = 0.35

        gs_ramp = nt.nodes.new("ShaderNodeValToRGB")
        gs_ramp.location = (220, 280)
        gs_ramp.parent = frame
        gs_ramp.color_ramp.interpolation = "EASE"
        edge_lo = max(0.10, outline_threshold - 0.05)
        edge_hi = min(0.98, outline_threshold + 0.03)
        outline_rgb = hex_to_linear_rgb(outline_hex, (0.04, 0.05, 0.08))
        gs_ramp.color_ramp.elements[0].position = 0.0
        gs_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        mid_el = gs_ramp.color_ramp.elements.new(edge_lo)
        mid_el.color = (1.0, 1.0, 1.0, 1.0)
        top_el = gs_ramp.color_ramp.elements[-1]
        top_el.position = edge_hi
        top_el.color = (outline_rgb[0], outline_rgb[1], outline_rgb[2], 1.0)
        nt.links.new(gs_lw.outputs["Facing"], gs_ramp.inputs["Fac"])

        _gm, _gfac, gin_a, gin_b, gout = make_mix_rgba(nt, frame, "MULTIPLY", 1.0, (430, 180))
        nt.links.new(albedo_out, gin_a)
        nt.links.new(gs_ramp.outputs["Color"], gin_b)

        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.location = (560, 40)
        diff.parent = frame
        diff.inputs["Roughness"].default_value = 1.0
        nt.links.new(gout, diff.inputs["Color"])

        emit = nt.nodes.new("ShaderNodeEmission")
        emit.location = (560, 200)
        emit.parent = frame
        emit.inputs["Strength"].default_value = 1.0
        nt.links.new(gout, emit.inputs["Color"])

        gs_mix = nt.nodes.new("ShaderNodeMixShader")
        gs_mix.location = (700, 100)
        gs_mix.parent = frame
        gs_mix.inputs["Fac"].default_value = goodsell_emission_mix
        nt.links.new(diff.outputs["BSDF"], gs_mix.inputs[1])
        nt.links.new(emit.outputs["Emission"], gs_mix.inputs[2])
        nt.links.new(gs_mix.outputs["Shader"], out_node.inputs["Surface"])
        return mat
    elif recipe_id == "ember_core":
        set_input(bsdf, ("Alpha",), opacity)
        em_lw = nt.nodes.new("ShaderNodeLayerWeight")
        em_lw.location = (-120, -520)
        em_lw.parent = frame
        em_lw.inputs["Blend"].default_value = 0.45

        em_inv = nt.nodes.new("ShaderNodeMath")
        em_inv.operation = "SUBTRACT"
        em_inv.use_clamp = True
        em_inv.location = (40, -520)
        em_inv.parent = frame
        em_inv.inputs[0].default_value = 1.0
        nt.links.new(em_lw.outputs["Facing"], em_inv.inputs[1])

        em_pw = nt.nodes.new("ShaderNodeMath")
        em_pw.operation = "POWER"
        em_pw.use_clamp = True
        em_pw.location = (180, -520)
        em_pw.parent = frame
        em_pw.inputs[1].default_value = ember_power
        nt.links.new(em_inv.outputs["Value"], em_pw.inputs[0])

        em_mul = nt.nodes.new("ShaderNodeMath")
        em_mul.operation = "MULTIPLY"
        em_mul.location = (320, -520)
        em_mul.parent = frame
        em_mul.inputs[1].default_value = max(0.4, emission_strength if emission_strength > 0.05 else 1.8)
        nt.links.new(em_pw.outputs["Value"], em_mul.inputs[0])

        core_rgb = hex_to_linear_rgb(ember_core_hex or emission_tint or "#ff6b35")
        set_color_input(bsdf, ("Emission Color", "Emission"), core_rgb)
        em_str_in = find_input(bsdf, ("Emission Strength",))
        if em_str_in is not None:
            nt.links.new(em_mul.outputs["Value"], em_str_in)
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        return mat
    elif recipe_id in ("glass_reveal", "frosted_crystal") or transmission > 0.01:
        trans_val = transmission if transmission > 0.01 else (1.0 - min(0.85, opacity * 0.35))
        set_input(bsdf, ("Transmission Weight", "Transmission"), max(0.0, min(1.0, trans_val)))
        set_input(bsdf, ("Alpha",), 1.0)
        if vol_density > 0.005 and is_cycles:
            vol_abs = nt.nodes.new("ShaderNodeVolumeAbsorption")
            vol_abs.location = (220, -280)
            vol_abs.parent = frame
            vol_abs.inputs["Color"].default_value = (vol_color[0], vol_color[1], vol_color[2], 1.0)
            density_scale = 0.085 if comp_id == "surface" else 0.85
            vol_abs.inputs["Density"].default_value = vol_density * density_scale
            nt.links.new(vol_abs.outputs["Volume"], out_node.inputs["Volume"])
        if is_cycles and trans_val >= 0.45:
            lp_shadow = nt.nodes.new("ShaderNodeLightPath")
            lp_shadow.location = (220, 260)
            lp_shadow.parent = frame

            transp_shadow = nt.nodes.new("ShaderNodeBsdfTransparent")
            transp_shadow.location = (220, 150)
            transp_shadow.parent = frame
            transp_shadow.inputs["Color"].default_value = (
                0.88 + 0.11 * vol_color[0],
                0.88 + 0.11 * vol_color[1],
                0.88 + 0.11 * vol_color[2],
                1.0,
            )

            mix_shadow = nt.nodes.new("ShaderNodeMixShader")
            mix_shadow.location = (430, 110)
            mix_shadow.parent = frame
            nt.links.new(lp_shadow.outputs["Is Shadow Ray"], mix_shadow.inputs["Fac"])
            nt.links.new(bsdf.outputs["BSDF"], mix_shadow.inputs[1])
            nt.links.new(transp_shadow.outputs["BSDF"], mix_shadow.inputs[2])
            nt.links.new(mix_shadow.outputs["Shader"], out_node.inputs["Surface"])
            return mat
    elif recipe_id == "ghost_shell":
        # Silhouette rim shell: transparent face-on over ligand, crisp satin Fresnel contour at edges
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.location = (-160, 280)
        lw.parent = frame
        lw.inputs["Blend"].default_value = 0.25

        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.location = (40, 280)
        pw.parent = frame
        pw.inputs[1].default_value = rim_power

        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        mul.location = (220, 280)
        mul.parent = frame
        mul.inputs[1].default_value = max(0.15, min(1.0, opacity * 1.15))

        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.location = (220, 170)
        transp.parent = frame

        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (430, 120)
        mix_sh.parent = frame

        nt.links.new(lw.outputs["Facing"], pw.inputs[0])
        nt.links.new(pw.outputs["Value"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], mix_sh.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])
        return mat
    else:
        set_input(bsdf, ("Alpha",), opacity)

    if emission_strength > 0.005:
        if emission_tint:
            set_color_input(bsdf, ("Emission Color", "Emission"), hex_to_linear_rgb(emission_tint))
        else:
            nt.links.new(albedo_out, find_input(bsdf, ("Emission Color", "Emission")))
        set_input(bsdf, ("Emission Strength",), emission_strength)

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


def resolve_object_recipe(obj, manifest):
    recipe = manifest.get("look_recipe") or {}
    comp_id = str(obj.get("kite_component") or infer_component_from_name(obj.name))
    mesh_key = str(obj.get("kite_mesh_key") or obj.name)
    components = recipe.get("components") or {}
    overrides = recipe.get("overrides") or {}
    base_spec = dict(components.get(comp_id) or {})
    if mesh_key in overrides and isinstance(overrides[mesh_key], dict):
        base_spec.update(overrides[mesh_key])
    return comp_id, base_spec


def apply_materials_and_visibility(scene, manifest, is_cycles, mat_cache=None):
    recipe = manifest.get("look_recipe") or {}
    if not recipe.get("components"):
        return
    rebuilt_any = False
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        comp_id, spec = resolve_object_recipe(obj, manifest)
        visible = bool(spec.get("visible", True))
        obj.hide_viewport = not visible
        obj.hide_render = not visible
        if not visible:
            continue
        shell_shadow = spec.get("shell_shadow")
        if shell_shadow is not None and hasattr(obj, "visible_shadow"):
            obj.visible_shadow = bool(shell_shadow)
        elif hasattr(obj, "visible_shadow"):
            recipe_id = str(spec.get("material_id") or "")
            obj.visible_shadow = recipe_id not in ("ghost_shell", "glass_reveal", "vellum_veil", "sea_glass")
        if comp_id == "surface" and hasattr(obj, "modifiers"):
            smooth_iters = max(0, min(8, int(spec.get("surface_smooth_iterations") or 0)))
            existing_mod = obj.modifiers.get("KITESurfaceSmooth")
            if smooth_iters > 0:
                mod = existing_mod or obj.modifiers.new("KITESurfaceSmooth", "CORRECTIVE_SMOOTH")
                mod.factor = max(0.05, min(1.0, float(spec.get("surface_smooth_factor", 0.45))))
                mod.iterations = smooth_iters
                mod.smooth_type = "LENGTH_WEIGHTED"
                mod.use_only_smooth = True
            elif existing_mod is not None:
                obj.modifiers.remove(existing_mod)
        if mat_cache is not None:
            sig = f"{int(bool(is_cycles))}|" + json.dumps(spec, sort_keys=True, ensure_ascii=True)
            if mat_cache.get(obj.name) == sig and obj.data.materials:
                continue
            mat_cache[obj.name] = sig
        rebuilt_any = True
        mat = build_kite_material(obj, comp_id, spec, is_cycles)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    if mat_cache is not None and rebuilt_any:
        for unused in list(bpy.data.materials):
            if unused.users == 0:
                bpy.data.materials.remove(unused)


def configure_camera(scene, cam_spec, scene_radius, reuse=False, look_recipe=None):
    pos_b = to_blender(cam_spec.get("position", [0.0, 0.0, 50.0]))
    tgt_b = to_blender(cam_spec.get("target", [0.0, 0.0, 0.0]))
    up_b = to_blender(cam_spec.get("up", [0.0, 1.0, 0.0]))

    forward_vec = tgt_b - pos_b
    dist = forward_vec.length
    if dist < 1e-6:
        forward_view = Vector((0.0, 1.0, 0.0))
        pos_b = tgt_b - forward_view * 50.0
        dist = 50.0
    else:
        forward_view = forward_vec / dist

    if up_b.length < 1e-6:
        up_b = Vector((0.0, 0.0, 1.0))
    else:
        up_b = up_b.normalized()

    cam_z = -forward_view
    cam_x = forward_view.cross(up_b)
    if cam_x.length < 1e-6:
        fallback_up = Vector((0.0, 0.0, 1.0)) if abs(forward_view.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        cam_x = forward_view.cross(fallback_up)
    cam_x.normalize()
    cam_y = cam_z.cross(cam_x).normalized()

    cam_obj = bpy.data.objects.get("KITECamera") if reuse else None
    if cam_obj is not None and cam_obj.type == "CAMERA" and cam_obj.data is not None:
        cam_data = cam_obj.data
    else:
        cam_data = bpy.data.cameras.new("KITECamera")
        cam_obj = bpy.data.objects.new("KITECamera", cam_data)
        scene.collection.objects.link(cam_obj)

    cam_override = (look_recipe or {}).get("camera") or {}
    macro_dof_scale = max(
        1.0,
        min(200.0, float(cam_override.get("macro_dof_scale") or cam_spec.get("macro_dof_scale") or 1.0)),
    )
    projection = str(cam_spec.get("projection") or "perspective").lower()
    fov_deg = max(10.0, min(120.0, float(cam_spec.get("fov_deg", 36.0))))
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0 * macro_dof_scale

    if projection == "orthographic":
        cam_data.type = "ORTHO"
        ortho_scale = cam_spec.get("ortho_scale")
        if ortho_scale is not None and float(ortho_scale) > 0.1:
            cam_data.ortho_scale = float(ortho_scale)
        else:
            cam_data.ortho_scale = max(4.0, 2.0 * dist * math.tan(math.radians(fov_deg) * 0.5))
    else:
        cam_data.type = "PERSP"
        cam_data.lens_unit = "FOV"
        cam_data.angle = math.radians(fov_deg)

    default_clip_start = max(0.05, min(0.5, scene_radius * 0.005))
    default_clip_end = max(2000.0, dist * 20.0, scene_radius * 40.0)
    raw_cs = cam_spec.get("clip_start")
    raw_ce = cam_spec.get("clip_end")
    if raw_cs is not None and raw_ce is not None and float(raw_ce) > float(raw_cs) + 0.1:
        cam_data.clip_start = max(0.05, float(raw_cs))
        cam_data.clip_end = max(cam_data.clip_start + 0.25, float(raw_ce))
    else:
        cam_data.clip_start = default_clip_start
        cam_data.clip_end = default_clip_end

    dof_enabled = bool(cam_spec.get("dof_enabled", False)) and projection != "orthographic"
    cam_data.dof.use_dof = dof_enabled
    focus_empty = bpy.data.objects.get("KITEFocusTarget")
    if dof_enabled:
        focus_pt = cam_spec.get("dof_focus_point")
        focus_dist = cam_spec.get("dof_focus_distance")
        if focus_pt and len(focus_pt) >= 3:
            focus_b = to_blender(focus_pt)
        elif focus_dist is not None and float(focus_dist) > 0.1:
            focus_b = pos_b + forward_view * float(focus_dist)
        else:
            focus_b = tgt_b
        if focus_empty is None:
            focus_empty = bpy.data.objects.new("KITEFocusTarget", None)
            focus_empty.empty_display_type = "PLAIN_AXES"
            focus_empty.empty_display_size = 0.8
            scene.collection.objects.link(focus_empty)
        focus_empty.location = focus_b
        cam_data.dof.focus_object = focus_empty
        cam_data.dof.aperture_fstop = max(0.05, min(64.0, float(cam_spec.get("dof_fstop") or 4.0)))
        cam_data.dof.aperture_blades = max(0, min(16, int(cam_spec.get("aperture_blades") or 7)))
    else:
        cam_data.dof.focus_object = None

    cam_obj.matrix_world = Matrix((
        (cam_x.x, cam_y.x, cam_z.x, pos_b.x),
        (cam_x.y, cam_y.y, cam_z.y, pos_b.y),
        (cam_x.z, cam_y.z, cam_z.z, pos_b.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
    scene.camera = cam_obj


def _box_blur_equirect(arr, radius_x=14, radius_y=10, passes=3):
    """Silky wrap-around separable blur producing out-of-focus studio backdrop bokeh."""
    out = arr.astype("float32", copy=True)
    h, w, _ = out.shape
    for _ in range(max(1, int(passes))):
        if radius_x > 0:
            acc = out.copy()
            for dx in range(1, radius_x + 1):
                acc += np.roll(out, dx, axis=1) + np.roll(out, -dx, axis=1)
            out = acc / float(2 * radius_x + 1)
        if radius_y > 0:
            pad = np.pad(out, ((radius_y, radius_y), (0, 0), (0, 0)), mode="edge")
            acc = np.zeros_like(out)
            for dy in range(0, 2 * radius_y + 1):
                acc += pad[dy : dy + h]
            out = acc / float(2 * radius_y + 1)
    return out


def _soft_roll_hdr(rgb, clamp_max=36.0, roll_gain=4.0):
    return np.where(
        rgb > clamp_max,
        clamp_max + np.log1p(np.maximum(0.0, rgb - clamp_max)) * roll_gain,
        rgb,
    )


def _synthesize_cyclorama_rgb(w, h, env_col, rim_col):
    v = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    u = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    el_deg = (v[:, None] - 0.5) * 180.0
    az_deg = (0.5 - u[None, :]) * 360.0

    # Smooth infinite photography cyclorama envelope: warm floor bounce -> sweep -> overhead ceiling fill
    t_sky = np.clip((el_deg + 90.0) / 180.0, 0.0, 1.0)
    floor_band = np.clip(1.0 - (t_sky / 0.42), 0.0, 1.0)
    ceil_band = np.clip((t_sky - 0.55) / 0.45, 0.0, 1.0)
    base_lum = 0.24 + 0.16 * floor_band + 0.28 * ceil_band
    rgb = np.broadcast_to(base_lum[:, :, None], (h, w, 3)).astype(np.float32).copy()
    rgb *= np.array(env_col, dtype=np.float32)[None, None, :]

    # Two studio negative-fill velvet flags at +/-105 deg for crisp metal & glass edge definition
    for flag_az in (-105.0, 105.0):
        d_az = np.abs((az_deg - flag_az + 180.0) % 360.0 - 180.0) / 34.0
        d_el = np.abs(el_deg - 10.0) / 26.0
        flag_dist = (d_az ** 3.0 + d_el ** 3.0) ** (1.0 / 3.0)
        flag_mask = np.clip(1.0 - np.clip((flag_dist - 0.65) / 0.35, 0.0, 1.0), 0.0, 1.0)
        flag_mask = flag_mask * flag_mask * (3.0 - 2.0 * flag_mask)
        rgb *= (1.0 - 0.72 * flag_mask)[:, :, None]

    def add_softbox(s_az, s_el, half_w, half_h, peak, col, feather=0.35):
        d_az = np.abs((az_deg - s_az + 180.0) % 360.0 - 180.0) / max(1e-3, half_w)
        d_el = np.abs(el_deg - s_el) / max(1e-3, half_h)
        s_dist = (d_az ** 3.2 + d_el ** 3.2) ** (1.0 / 3.2)
        m = np.clip(1.0 - np.clip((s_dist - (1.0 - feather)) / feather, 0.0, 1.0), 0.0, 1.0)
        m = m * m * (3.0 - 2.0 * m)
        falloff = 1.0 - 0.18 * np.clip(s_dist, 0.0, 1.0)
        rgb[:] += (m * falloff * peak)[:, :, None] * np.array(col, dtype=np.float32)[None, None, :]

    # 1. Main Key Octabox (centered at az=0 deg -> peak_phi_deg=0.0)
    add_softbox(0.0, 32.0, 24.0, 20.0, 13.5, (1.0, 0.99, 0.97), feather=0.38)
    # 2. Broad Camera-Left Fill Scrim
    add_softbox(-72.0, 16.0, 34.0, 24.0, 5.2, (0.94, 0.97, 1.0), feather=0.45)
    # 3. Overhead Top Strip Softbox
    add_softbox(12.0, 74.0, 46.0, 16.0, 7.2, (0.98, 0.99, 1.0), feather=0.42)
    # 4. Sculpting Backlight / Rim Kicker Strip
    add_softbox(148.0, 22.0, 22.0, 26.0, 15.0, rim_col, feather=0.36)
    return rgb


def _load_blender_world_exr_rgb(filename, clamp_max=36.0, roll_gain=4.0):
    base_dir = os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles", "studiolights", "world")
    exr_path = os.path.join(base_dir, filename)
    if not os.path.isfile(exr_path):
        return None, 0.0, 0
    src_name = f"KITESrcWorld_{filename}"
    src_img = bpy.data.images.get(src_name)
    if src_img is None:
        src_img = bpy.data.images.load(exr_path, check_existing=True)
        src_img.name = src_name
    w, h = int(src_img.size[0]), int(src_img.size[1])
    if w <= 0 or h <= 0:
        return None, 0.0, 0
    arr = np.array(src_img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, :3]
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    iy, ix = np.unravel_index(np.argmax(lum), lum.shape)
    peak_u = (ix + 0.5) / float(w)
    peak_phi_deg = (0.5 - peak_u) * 360.0
    arr = _soft_roll_hdr(arr, clamp_max=clamp_max, roll_gain=roll_gain)
    return arr, peak_phi_deg, int(ix)


def build_or_load_studio_hdri(hdri_preset, env_col, rim_col, make_backdrop=False, hdri_bg_strength=0.55):
    """Builds or loads a Blender-local / procedural studio HDRI without bundling binary EXR assets."""
    global np
    try:
        import numpy as np_mod
        np = np_mod
    except Exception:
        return None, None, 0.0

    preset_key = str(hdri_preset or "none").lower().strip()
    rim_tag = f"{int(round(rim_col[0]*100))}_{int(round(rim_col[1]*100))}_{int(round(rim_col[2]*100))}"
    w, h = 1024, 512
    peak_phi_deg = 0.0
    rgb = None

    if preset_key == "blender_studio":
        loaded = _load_blender_world_exr_rgb("studio.exr", clamp_max=36.0, roll_gain=4.0)
        if loaded[0] is not None:
            rgb, peak_phi_deg, _ = loaded
            h, w = rgb.shape[0], rgb.shape[1]
            # Lift dark room floor/walls slightly so studio reflections stay crisp yet SSS crevices glow
            rgb = rgb + 0.14 * np.array(env_col, dtype=np.float32)[None, None, :]
    elif preset_key == "blender_interior":
        loaded = _load_blender_world_exr_rgb("interior.exr", clamp_max=28.0, roll_gain=3.0)
        if loaded[0] is not None:
            rgb, peak_phi_deg, _ = loaded
            h, w = rgb.shape[0], rgb.shape[1]
    elif preset_key == "blender_courtyard":
        loaded = _load_blender_world_exr_rgb("courtyard.exr", clamp_max=32.0, roll_gain=3.5)
        if loaded[0] is not None:
            rgb, peak_phi_deg, _ = loaded
            h, w = rgb.shape[0], rgb.shape[1]
    elif preset_key == "blender_studio_cyclorama":
        cyc = _synthesize_cyclorama_rgb(w, h, env_col, rim_col)
        loaded = _load_blender_world_exr_rgb("studio.exr", clamp_max=36.0, roll_gain=4.0)
        if loaded[0] is not None:
            st_rgb, _st_phi, ix_peak = loaded
            if st_rgb.shape[0] == h and st_rgb.shape[1] == w:
                st_aligned = np.roll(st_rgb, (w // 2) - ix_peak, axis=1)
                rgb = st_aligned * 0.68 + cyc * 0.42
        if rgb is None:
            rgb = cyc
        peak_phi_deg = 0.0

    if rgb is None:
        rgb = _synthesize_cyclorama_rgb(w, h, env_col, rim_col)
        peak_phi_deg = 0.0

    img_name = f"KITEHdriEnv_{preset_key}_{rim_tag}"
    env_img = bpy.data.images.get(img_name)
    if env_img is None or env_img.size[0] != w or env_img.size[1] != h:
        if env_img is not None:
            bpy.data.images.remove(env_img)
        env_img = bpy.data.images.new(img_name, width=w, height=h, alpha=True, float_buffer=True)
        try:
            env_img.colorspace_settings.name = "Linear Rec.709"
        except Exception:
            pass

    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 250.0)
    env_img.pixels.foreach_set(rgba.ravel())

    bg_img = None
    if make_backdrop:
        bg_name = f"KITEHdriBackdrop_{preset_key}_{rim_tag}"
        bg_img = bpy.data.images.get(bg_name)
        if bg_img is None or bg_img.size[0] != w or bg_img.size[1] != h:
            if bg_img is not None:
                bpy.data.images.remove(bg_img)
            bg_img = bpy.data.images.new(bg_name, width=w, height=h, alpha=True, float_buffer=True)
            try:
                bg_img.colorspace_settings.name = "Linear Rec.709"
            except Exception:
                pass
        blurred = _box_blur_equirect(rgb, radius_x=16, radius_y=12, passes=3)
        blurred = (blurred / (1.0 + 0.35 * blurred)) * float(max(0.05, hdri_bg_strength))
        bg_rgba = np.ones((h, w, 4), dtype=np.float32)
        bg_rgba[:, :, :3] = np.clip(blurred, 0.0, 1.35)
        bg_img.pixels.foreach_set(bg_rgba.ravel())

    return env_img, bg_img, float(peak_phi_deg)


def _unlink_socket(nt, sock):
    for lk in list(nt.links):
        if lk.to_socket == sock:
            nt.links.remove(lk)


def configure_world(scene, manifest):
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("KITEWorld")
        scene.world = world
    if hasattr(world, "use_nodes") and (world.node_tree is None or bpy.app.version < (5, 0, 0)):
        world.use_nodes = True

    nt = world.node_tree
    env_bg = nt.nodes.get("KITEEnvBG")
    cam_bg = nt.nodes.get("KITECamBG")
    if env_bg is None or cam_bg is None:
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputWorld")
        mix_node = nt.nodes.new("ShaderNodeMixShader")
        mix_node.name = "KITEWorldMix"
        lp_node = nt.nodes.new("ShaderNodeLightPath")
        env_bg = nt.nodes.new("ShaderNodeBackground")
        env_bg.name = "KITEEnvBG"
        cam_bg = nt.nodes.new("ShaderNodeBackground")
        cam_bg.name = "KITECamBG"
        nt.links.new(lp_node.outputs["Is Camera Ray"], mix_node.inputs[0])
        nt.links.new(env_bg.outputs["Background"], mix_node.inputs[1])
        nt.links.new(cam_bg.outputs["Background"], mix_node.inputs[2])
        nt.links.new(mix_node.outputs["Shader"], out_node.inputs["Surface"])

    recipe = manifest.get("look_recipe") or {}
    lighting = recipe.get("lighting") or {}
    world_spec = recipe.get("world") or {}
    preset = str(manifest.get("lighting_preset") or lighting.get("rig_id") or "soft_studio")
    env_int = float(lighting.get("env_strength") or manifest.get("env_intensity") or 1.0)
    warmth = float(lighting.get("warmth") or 0.0)

    if preset in ("warm-studio", "soft_wax"):
        env_col = (1.0, 0.96, 0.91)
        env_strength = 1.08 * env_int
    elif preset in ("dark-jewel", "three_point", "rim_backlit"):
        env_col = (0.88, 0.92, 1.0)
        env_strength = 0.98 * env_int
    else:
        env_col = (0.97, 0.985, 1.0)
        env_strength = 1.22 * env_int

    env_col = (
        max(0.5, min(1.1, env_col[0] + warmth * 0.08)),
        env_col[1],
        max(0.5, min(1.1, env_col[2] - warmth * 0.08)),
    )
    rim_col = hex_to_linear_rgb(lighting.get("rim_color_hex") or "#eff8ff")

    hdri_preset = str(lighting.get("hdri_preset") or manifest.get("hdri_preset") or "none").lower().strip()
    show_hdri_bg = bool(
        lighting.get("hdri_show_background") or world_spec.get("hdri_show_background")
    ) and hdri_preset not in ("", "none", "procedural_dome")
    hdri_bg_strength = float(
        world_spec.get("hdri_bg_strength") or lighting.get("hdri_bg_strength") or 0.55
    )

    if hdri_preset not in ("", "none", "procedural_dome"):
        env_img, bg_img, peak_phi_deg = build_or_load_studio_hdri(
            hdri_preset,
            env_col,
            rim_col,
            make_backdrop=show_hdri_bg,
            hdri_bg_strength=hdri_bg_strength,
        )
    else:
        env_img, bg_img, peak_phi_deg = None, None, 0.0

    if env_img is not None:
        cam_spec = manifest.get("camera") or {}
        if scene.camera is not None:
            cam_pos = scene.camera.location
        else:
            cam_pos = to_blender(cam_spec.get("position", [0.0, 0.0, 50.0]))
        tgt_b = to_blender(cam_spec.get("target", [0.0, 0.0, 0.0]))
        if bool(lighting.get("pinned_to_world")):
            desired_key_phi = math.radians(float(lighting.get("hdri_rotation_deg") or 42.0))
        else:
            cam_phi = math.atan2(cam_pos.y - tgt_b.y, cam_pos.x - tgt_b.x)
            desired_key_phi = cam_phi + math.radians(float(lighting.get("hdri_rotation_deg") or 42.0))
        rot_z = math.radians(peak_phi_deg) - desired_key_phi

        h_tc = nt.nodes.get("KITEHdriTexCoord") or nt.nodes.new("ShaderNodeTexCoord")
        h_tc.name = "KITEHdriTexCoord"
        h_tc.location = (-860, -140)
        h_map = nt.nodes.get("KITEHdriMapping") or nt.nodes.new("ShaderNodeMapping")
        h_map.name = "KITEHdriMapping"
        h_map.vector_type = "POINT"
        h_map.location = (-640, -140)
        h_map.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)

        h_tex = nt.nodes.get("KITEHdriEnvTex") or nt.nodes.new("ShaderNodeTexEnvironment")
        h_tex.name = "KITEHdriEnvTex"
        h_tex.location = (-360, -140)
        h_tex.image = env_img

        _unlink_socket(nt, env_bg.inputs["Color"])
        nt.links.new(h_tc.outputs["Generated"], h_map.inputs["Vector"])
        nt.links.new(h_map.outputs["Vector"], h_tex.inputs["Vector"])
        nt.links.new(h_tex.outputs["Color"], env_bg.inputs["Color"])
        env_bg.inputs["Strength"].default_value = max(0.02, env_int)

        if hasattr(world, "cycles") and hasattr(world.cycles, "sampling_method"):
            try:
                world.cycles.sampling_method = "AUTOMATIC"
            except Exception:
                pass

        if show_hdri_bg and bg_img is not None:
            hb_tex = nt.nodes.get("KITEHdriBgTex") or nt.nodes.new("ShaderNodeTexEnvironment")
            hb_tex.name = "KITEHdriBgTex"
            hb_tex.location = (-360, -400)
            hb_tex.image = bg_img
            _unlink_socket(nt, cam_bg.inputs["Color"])
            nt.links.new(h_map.outputs["Vector"], hb_tex.inputs["Vector"])
            nt.links.new(hb_tex.outputs["Color"], cam_bg.inputs["Color"])
            cam_bg.inputs["Strength"].default_value = 1.0
        else:
            _unlink_socket(nt, cam_bg.inputs["Color"])
    else:
        dome_tc = nt.nodes.get("KITEEnvTexCoord") or nt.nodes.new("ShaderNodeTexCoord")
        dome_tc.name = "KITEEnvTexCoord"
        dome_tc.location = (-740, 140)
        dome_sep = nt.nodes.get("KITEEnvSepXYZ") or nt.nodes.new("ShaderNodeSeparateXYZ")
        dome_sep.name = "KITEEnvSepXYZ"
        dome_sep.location = (-540, 140)
        dome_ramp = nt.nodes.get("KITEEnvDomeRamp") or nt.nodes.new("ShaderNodeValToRGB")
        dome_ramp.name = "KITEEnvDomeRamp"
        dome_ramp.location = (-320, 140)
        _unlink_socket(nt, env_bg.inputs["Color"])
        nt.links.new(dome_tc.outputs["Generated"], dome_sep.inputs["Vector"])
        nt.links.new(dome_sep.outputs["Z"], dome_ramp.inputs["Fac"])
        nt.links.new(dome_ramp.outputs["Color"], env_bg.inputs["Color"])

        while len(dome_ramp.color_ramp.elements) < 3:
            dome_ramp.color_ramp.elements.new(0.5)
        while len(dome_ramp.color_ramp.elements) > 3:
            dome_ramp.color_ramp.elements.remove(dome_ramp.color_ramp.elements[-1])
        dome_ramp.color_ramp.elements[0].position = 0.05
        dome_ramp.color_ramp.elements[0].color = (env_col[0] * 0.52, env_col[1] * 0.53, env_col[2] * 0.56, 1.0)
        dome_ramp.color_ramp.elements[1].position = 0.48
        dome_ramp.color_ramp.elements[1].color = (env_col[0] * 1.00, env_col[1] * 1.02, env_col[2] * 1.05, 1.0)
        dome_ramp.color_ramp.elements[2].position = 0.88
        dome_ramp.color_ramp.elements[2].color = (
            min(1.8, env_col[0] * 1.65),
            min(1.8, env_col[1] * 1.65),
            min(1.8, env_col[2] * 1.65),
            1.0,
        )

        env_bg.inputs["Color"].default_value = (env_col[0], env_col[1], env_col[2], 1.0)
        env_bg.inputs["Strength"].default_value = max(0.02, env_strength)
        _unlink_socket(nt, cam_bg.inputs["Color"])

    transparent_bg = bool(manifest.get("transparent_bg", False))
    always_transparent_film = bool(manifest.get("always_transparent_film", False))
    use_blender_backdrop = bool(world_spec.get("use_blender_backdrop", False))
    bg_mode = str(world_spec.get("bg_mode") or "").lower()

    if not (show_hdri_bg and bg_img is not None):
        _unlink_socket(nt, cam_bg.inputs["Color"])
        if bg_mode == "radial" and (world_spec.get("bg_center_hex") or world_spec.get("bg_top_hex")):
            center_rgb = hex_to_linear_rgb(
                world_spec.get("bg_center_hex") or world_spec.get("bg_top_hex") or "#161b26"
            )
            edge_rgb = hex_to_linear_rgb(
                world_spec.get("bg_edge_hex") or world_spec.get("bg_bottom_hex") or "#040508"
            )
            rad_span = max(0.6, min(2.5, float(world_spec.get("bg_radial_span") or 1.32)))

            tc = nt.nodes.get("KITERadTexCoord") or nt.nodes.new("ShaderNodeTexCoord")
            tc.name = "KITERadTexCoord"
            tc.location = (-980, -420)

            sub = nt.nodes.get("KITERadSub") or nt.nodes.new("ShaderNodeVectorMath")
            sub.name = "KITERadSub"
            sub.operation = "SUBTRACT"
            sub.location = (-800, -420)
            sub.inputs[1].default_value = (0.5, 0.5, 0.0)

            scl = nt.nodes.get("KITERadScale") or nt.nodes.new("ShaderNodeVectorMath")
            scl.name = "KITERadScale"
            scl.operation = "MULTIPLY"
            scl.location = (-620, -420)
            scl.inputs[1].default_value = (2.0, 2.0, 0.0)

            ln = nt.nodes.get("KITERadLen") or nt.nodes.new("ShaderNodeVectorMath")
            ln.name = "KITERadLen"
            ln.operation = "LENGTH"
            ln.location = (-440, -420)

            mr = nt.nodes.get("KITERadRange") or nt.nodes.new("ShaderNodeMapRange")
            mr.name = "KITERadRange"
            mr.interpolation_type = "SMOOTHERSTEP"
            mr.clamp = True
            mr.location = (-260, -420)
            mr.inputs["From Min"].default_value = 0.0
            mr.inputs["From Max"].default_value = rad_span
            mr.inputs["To Min"].default_value = 0.0
            mr.inputs["To Max"].default_value = 1.0

            mx = nt.nodes.get("KITERadMix") or nt.nodes.new("ShaderNodeMix")
            mx.name = "KITERadMix"
            mx.data_type = "RGBA"
            mx.blend_type = "MIX"
            mx.location = (-80, -420)
            m_fac, m_a, m_b, m_res = resolve_mix_rgba_sockets(mx)
            m_a.default_value = (center_rgb[0], center_rgb[1], center_rgb[2], 1.0)
            m_b.default_value = (edge_rgb[0], edge_rgb[1], edge_rgb[2], 1.0)

            nt.links.new(tc.outputs["Window"], sub.inputs[0])
            nt.links.new(sub.outputs["Vector"], scl.inputs[0])
            nt.links.new(scl.outputs["Vector"], ln.inputs[0])
            nt.links.new(ln.outputs["Value"], mr.inputs["Value"])
            nt.links.new(mr.outputs["Result"], m_fac)
            nt.links.new(m_res, cam_bg.inputs["Color"])
            cam_bg.inputs["Strength"].default_value = 1.0
        else:
            bg_rgb = hex_to_linear_rgb(manifest.get("background_hex", "#ffffff"))
            lum = 0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]
            cam_strength = 1.0 if transparent_bg else (3.6 if lum >= 0.92 else 1.0)
            cam_bg.inputs["Color"].default_value = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0)
            cam_bg.inputs["Strength"].default_value = cam_strength

    # When always_transparent_film is true, PNG/EXR outputs keep clean alpha so host TS compositor
    # produces exact linear-light #FFFFFF without AgX dulling white, while .blend retains camera BG.
    use_film_transparent = (
        bool(transparent_bg or always_transparent_film)
        and not (show_hdri_bg and bg_img is not None)
        and not use_blender_backdrop
    )
    scene.render.film_transparent = use_film_transparent
    if hasattr(scene, "cycles") and hasattr(scene.cycles, "film_transparent_glass"):
        scene.cycles.film_transparent_glass = use_film_transparent

    req_vt = str(manifest.get("view_transform") or "AgX")
    vt_items = resolve_enum_items(scene.view_settings, "view_transform")
    for vt in (req_vt, "AgX", "Filmic", "Standard"):
        if not vt_items or vt in vt_items:
            try:
                scene.view_settings.view_transform = vt
                break
            except Exception:
                pass

    req_look = manifest.get("agx_look") or "AgX - Medium High Contrast"
    look_items = resolve_enum_items(scene.view_settings, "look")
    if req_look and (not look_items or req_look in look_items):
        try:
            scene.view_settings.look = req_look
        except Exception:
            pass
    elif look_items:
        for cand in ("AgX - Medium High Contrast", "AgX - Base Contrast", "None"):
            if cand in look_items:
                try:
                    scene.view_settings.look = cand
                    break
                except Exception:
                    pass

    exposure = max(0.1, float(manifest.get("exposure") or 1.0))
    scene.view_settings.exposure = math.log2(exposure)


def _new_comp_node(nt, candidates):
    for cls_name in candidates:
        try:
            return nt.nodes.new(cls_name)
        except Exception:
            continue
    return None


def configure_compositor(scene, manifest, width, height):
    comp_cfg = (manifest.get("look_recipe") or {}).get("compositor") or {}
    depth_fog = manifest.get("depth_fog") or {}
    fog_front = max(0.0, min(1.0, float(depth_fog.get("front_intensity") or 0.0)))
    fog_back = max(0.0, min(1.0, float(depth_fog.get("back_intensity") or 0.0)))
    fog_active = bool(depth_fog.get("enabled", False)) and (fog_front > 0.005 or fog_back > 0.005)
    look_comp_active = not scene.render.film_transparent and bool(comp_cfg.get("enabled", False))

    if getattr(scene, "view_layers", None) and len(scene.view_layers) > 0:
        try:
            scene.view_layers[0].use_pass_z = bool(fog_active)
        except Exception:
            pass

    if bpy.app.version < (5, 0, 0) or (not fog_active and not look_comp_active):
        scene.render.use_compositing = False
        return

    ng = bpy.data.node_groups.get("KITECompositor")
    if ng is None:
        ng = bpy.data.node_groups.new("KITECompositor", "CompositorNodeTree")
    ng.nodes.clear()

    has_out_sock = any(
        getattr(item, "in_out", "") == "OUTPUT" and getattr(item, "name", "") == "Image"
        for item in ng.interface.items_tree
    )
    if not has_out_sock:
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    scene.compositing_node_group = ng
    scene.render.use_compositing = True
    if hasattr(scene.render, "compositor_device"):
        try:
            scene.render.compositor_device = "GPU"
        except Exception:
            pass

    rl = ng.nodes.new("CompositorNodeRLayers")
    rl.location = (-680, 0)
    cur_sock = rl.outputs["Image"]

    if fog_active:
        depth_sock = rl.outputs.get("Depth") or rl.outputs.get("Z")
        alpha_sock = rl.outputs.get("Alpha")
        if depth_sock is not None:
            focus_dist = max(0.5, float(depth_fog.get("focus_distance") or 42.0))
            clear_half = max(0.5, float(depth_fog.get("clear_half_width") or 8.0))
            front_start = max(0.1, focus_dist - clear_half)
            near_dist = max(0.05, min(front_start - 0.5, float(depth_fog.get("near_distance") or max(0.2, front_start - 24.0))))
            back_start = max(0.5, focus_dist + clear_half)
            far_dist = max(back_start + 0.5, float(depth_fog.get("far_distance") or (back_start + 32.0)))
            fog_rgb = hex_to_linear_rgb(depth_fog.get("color_hex") or manifest.get("background_hex") or "#ffffff")

            front_sock = None
            if fog_front > 0.005:
                mr_f = _new_comp_node(ng, ("ShaderNodeMapRange", "CompositorNodeMapRange"))
                if mr_f is not None:
                    mr_f.data_type = "FLOAT"
                    mr_f.interpolation_type = "SMOOTHERSTEP"
                    mr_f.clamp = True
                    mr_f.location = (-440, 180)
                    set_input(mr_f, ("From Min",), front_start)
                    set_input(mr_f, ("From Max",), near_dist)
                    set_input(mr_f, ("To Min",), 0.0)
                    set_input(mr_f, ("To Max",), fog_front)
                    ng.links.new(depth_sock, find_input(mr_f, ("Value",)))
                    front_sock = mr_f.outputs.get("Result") or mr_f.outputs[0]

            back_sock = None
            if fog_back > 0.005:
                mr_b = _new_comp_node(ng, ("ShaderNodeMapRange", "CompositorNodeMapRange"))
                if mr_b is not None:
                    mr_b.data_type = "FLOAT"
                    mr_b.interpolation_type = "SMOOTHERSTEP"
                    mr_b.clamp = True
                    mr_b.location = (-440, 20)
                    set_input(mr_b, ("From Min",), back_start)
                    set_input(mr_b, ("From Max",), far_dist)
                    set_input(mr_b, ("To Min",), 0.0)
                    set_input(mr_b, ("To Max",), fog_back)
                    ng.links.new(depth_sock, find_input(mr_b, ("Value",)))
                    back_sock = mr_b.outputs.get("Result") or mr_b.outputs[0]

            fog_fac_sock = None
            if front_sock is not None and back_sock is not None:
                mx = _new_comp_node(ng, ("ShaderNodeMath", "CompositorNodeMath"))
                if mx is not None:
                    mx.operation = "MAXIMUM"
                    mx.use_clamp = True
                    mx.location = (-260, 100)
                    ng.links.new(front_sock, mx.inputs[0])
                    ng.links.new(back_sock, mx.inputs[1])
                    fog_fac_sock = mx.outputs.get("Value") or mx.outputs[0]
            else:
                fog_fac_sock = front_sock or back_sock

            if fog_fac_sock is not None and alpha_sock is not None:
                mul_a = _new_comp_node(ng, ("ShaderNodeMath", "CompositorNodeMath"))
                if mul_a is not None:
                    mul_a.operation = "MULTIPLY"
                    mul_a.use_clamp = True
                    mul_a.location = (-120, 100)
                    ng.links.new(fog_fac_sock, mul_a.inputs[0])
                    ng.links.new(alpha_sock, mul_a.inputs[1])
                    fog_fac_sock = mul_a.outputs.get("Value") or mul_a.outputs[0]

            if fog_fac_sock is not None:
                _fm, ffac, fa, fb, fres = make_mix_rgba(ng, None, "MIX", None, (-10, 20))
                ng.links.new(fog_fac_sock, ffac)
                ng.links.new(cur_sock, fa)
                if fb is not None:
                    fb.default_value = (float(fog_rgb[0]), float(fog_rgb[1]), float(fog_rgb[2]), 1.0)
                cur_sock = fres

    if look_comp_active:
        fog_strength = max(0.0, min(1.0, float(comp_cfg.get("fog_glow_strength") or 0.0)))
        if fog_strength > 0.001:
            glare = ng.nodes.new("CompositorNodeGlare")
            glare.location = (160, 40)
            set_input(glare, ("Type",), "Fog Glow")
            set_input(glare, ("Quality",), "High")
            set_input(
                glare,
                ("Threshold", "Highlights Threshold"),
                max(0.2, min(10.0, float(comp_cfg.get("fog_glow_threshold") or 1.45))),
            )
            set_input(glare, ("Strength",), fog_strength)
            set_input(
                glare,
                ("Size",),
                max(0.05, min(1.0, float(comp_cfg.get("fog_glow_size") or 0.62))),
            )
            ng.links.new(cur_sock, glare.inputs["Image"])
            cur_sock = glare.outputs["Image"]

        vig_strength = max(0.0, min(0.85, float(comp_cfg.get("vignette_strength") or 0.0)))
        if vig_strength > 0.001:
            em = ng.nodes.new("CompositorNodeEllipseMask")
            em.location = (-260, -240)
            set_input(em, ("Operation",), "Add")
            set_input(em, ("Value",), 1.0)
            set_input(em, ("Position",), (0.5, 0.5))
            set_input(em, ("Size",), (0.88, 0.88))

            blur_px = max(60.0, float(min(width, height)) * 0.28)
            bl = ng.nodes.new("CompositorNodeBlur")
            bl.location = (-40, -240)
            set_input(bl, ("Type",), "Fast Gaussian")
            set_input(bl, ("Size",), (blur_px, blur_px))
            set_input(bl, ("Separable",), True)
            ng.links.new(em.outputs["Mask"], bl.inputs["Image"])

            _vm, vfac, va, vb, vres = make_mix_rgba(ng, None, "MULTIPLY", vig_strength, (320, 0))
            ng.links.new(cur_sock, va)
            ng.links.new(bl.outputs["Image"], vb)
            cur_sock = vres

    ngo = ng.nodes.new("NodeGroupOutput")
    ngo.location = (540, 0)
    out_in = ngo.inputs.get("Image") or ngo.inputs[0]
    ng.links.new(cur_sock, out_in)


def configure_lights(scene, manifest, scene_radius, reuse=False):
    recipe = manifest.get("look_recipe") or {}
    lighting_cfg = recipe.get("lighting") or {}
    area_lights_scale = max(0.0, min(3.0, float(lighting_cfg.get("area_lights_scale", 1.0))))
    if area_lights_scale <= 0.001:
        for obj in list(bpy.data.objects):
            if obj.type == "LIGHT" and obj.name.startswith("KITELight_"):
                obj.hide_render = True
                obj.hide_viewport = True
        return

    lights = manifest.get("lights") or []
    scale_r = max(12.0, float(scene_radius or 24.0))
    if not lights:
        lights = [
            {
                "position": [scale_r * 1.1, scale_r * 1.35, scale_r * 1.25],
                "target": [0.0, 0.0, 0.0],
                "color_hex": "#ffffff",
                "intensity": 5.5,
                "width": scale_r * 1.15,
                "height": scale_r * 1.15,
            },
            {
                "position": [-scale_r * 1.15, scale_r * 0.65, scale_r * 0.9],
                "target": [0.0, 0.0, 0.0],
                "color_hex": "#f4f8ff",
                "intensity": 3.4,
                "width": scale_r * 0.95,
                "height": scale_r * 0.95,
            },
            {
                "position": [-scale_r * 0.85, -scale_r * 0.55, -scale_r * 1.1],
                "target": [0.0, 0.0, 0.0],
                "color_hex": "#f8fafc",
                "intensity": 2.8,
                "width": scale_r * 0.9,
                "height": scale_r * 0.9,
            },
        ]

    spread_list = [
        lighting_cfg.get("key_spread_deg"),
        lighting_cfg.get("fill_spread_deg"),
        lighting_cfg.get("rim_spread_deg"),
        lighting_cfg.get("pocket_spread_deg"),
    ]
    shape_list = [
        lighting_cfg.get("key_shape"),
        lighting_cfg.get("fill_shape"),
        lighting_cfg.get("rim_shape"),
        lighting_cfg.get("pocket_shape"),
    ]
    pocket_type = str(lighting_cfg.get("pocket_light_type") or "AREA").upper()
    rim_aspect = max(0.25, min(5.0, float(lighting_cfg.get("rim_aspect") or 1.85)))

    for idx, spec in enumerate(lights):
        name = f"KITELight_{idx}"
        light_obj = bpy.data.objects.get(name) if reuse else None
        if light_obj is not None and light_obj.type == "LIGHT" and light_obj.data is not None:
            light_data = light_obj.data
        else:
            light_data = bpy.data.lights.new(name, type="AREA")
            light_obj = bpy.data.objects.new(name, light_data)
            scene.collection.objects.link(light_obj)

        pos_b = to_blender(spec.get("position", [26.0, 34.0, 32.0]))
        tgt_b = to_blender(spec.get("target", [0.0, 0.0, 0.0]))
        w = max(1.0, float(spec.get("width", 20.0)))
        h = max(1.0, float(spec.get("height", w)))

        if idx == 3 and pocket_type == "SPOT":
            if light_data.type != "SPOT":
                light_data.type = "SPOT"
                light_data = light_obj.data
            p_spread = spread_list[3] if (3 < len(spread_list) and spread_list[3] is not None) else 44.0
            light_data.spot_size = math.radians(max(10.0, min(140.0, float(p_spread))))
            light_data.spot_blend = 0.55
            light_data.shadow_soft_size = max(1.0, w * 0.15)
        else:
            if light_data.type != "AREA":
                light_data.type = "AREA"
                light_data = light_obj.data
            req_shape = str(shape_list[idx] or "").upper() if idx < len(shape_list) else ""
            if req_shape in ("RECTANGLE", "ELLIPSE", "SQUARE", "DISK"):
                light_data.shape = req_shape
            else:
                light_data.shape = "DISK"
            if light_data.shape in ("RECTANGLE", "ELLIPSE"):
                light_data.size = w
                light_data.size_y = h * (rim_aspect if (idx == 2 and abs(w - h) < 1e-2) else 1.0)
            else:
                light_data.size = max(w, h)
            if idx < len(spread_list) and spread_list[idx] is not None and hasattr(light_data, "spread"):
                light_data.spread = math.radians(max(10.0, min(180.0, float(spread_list[idx]))))

        col = hex_to_linear_rgb(spec.get("color_hex", "#ffffff"))
        light_data.color = col
        radius_a = 0.5 * max(w, h)
        eff_area_sq = max(100.0, (pos_b - tgt_b).length_squared + radius_a * radius_a)
        intensity = float(spec.get("intensity", 4.0)) * area_lights_scale
        light_data.energy = max(5.0, intensity * eff_area_sq * 1.38)

        light_obj.location = pos_b
        direction = tgt_b - pos_b
        if direction.length_squared > 1e-6:
            light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        if hasattr(light_obj, "visible_camera"):
            light_obj.visible_camera = False
        light_obj.hide_render = False
        light_obj.hide_viewport = False

    if reuse:
        for obj in list(bpy.data.objects):
            if obj.type == "LIGHT" and obj.name.startswith("KITELight_"):
                try:
                    idx = int(obj.name.split("_")[-1])
                    if idx >= len(lights):
                        obj.hide_render = True
                        obj.hide_viewport = True
                except Exception:
                    pass


def manifest_uses_shader_raytrace(manifest):
    recipe = manifest.get("look_recipe") or {}
    specs = []
    components = recipe.get("components")
    if isinstance(components, dict):
        specs.extend(v for v in components.values() if isinstance(v, dict))
    overrides = recipe.get("overrides")
    if isinstance(overrides, dict):
        specs.extend(v for v in overrides.values() if isinstance(v, dict))
    for spec in specs:
        if spec.get("visible", True) is False:
            continue
        recipe_id = str(spec.get("material_id") or "matte_clay")
        cavity_ao = max(0.0, min(1.0, float(spec.get("cavity_ao", 0.25))))
        sss_weight = max(0.0, min(1.0, float(spec.get("sss_weight", 0.0))))
        inside_ao = max(0.0, min(1.0, float(spec.get("inside_ao_strength", 0.0))))
        ao_preserve = bool(spec.get("ao_preserve_with_sss", False) or spec.get("ao_shadow_hex"))
        eff_cavity_ao = cavity_ao if ao_preserve else cavity_ao * max(0.0, 1.0 - sss_weight * 0.92)
        if (eff_cavity_ao > 0.005 or inside_ao > 0.005) and recipe_id not in ("ghost_shell", "glow_hbond", "vellum_veil", "sea_glass"):
            return True
    return False


def configure_render_engine(scene, manifest, backend_cache=None):
    req_engine = str(manifest.get("engine") or "cycles").lower()
    req_device = str(manifest.get("device") or "auto").lower()
    samples = max(1, min(4096, int(manifest.get("samples") or 64)))
    denoise = bool(manifest.get("denoise", True))

    device_used = "CPU"
    engine_used = "CYCLES"

    if req_engine == "eevee":
        for cand in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = cand
                engine_used = cand
                break
            except Exception:
                pass
        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = max(1, min(1024, samples))
            if hasattr(scene.eevee, "use_raytracing"):
                try:
                    scene.eevee.use_raytracing = True
                except Exception:
                    pass
        device_used = "GPU"
        return engine_used, device_used

    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    use_adaptive = manifest.get("cycles_adaptive_sampling")
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True if use_adaptive is None else bool(use_adaptive)
        thresh = manifest.get("cycles_adaptive_threshold")
        scene.cycles.adaptive_threshold = max(0.001, min(0.25, float(thresh if thresh is not None else 0.02)))
    if hasattr(scene.cycles, "max_bounces"):
        scene.cycles.max_bounces = max(1, min(32, int(manifest.get("cycles_max_bounces") or 12)))
    if hasattr(scene.cycles, "diffuse_bounces"):
        scene.cycles.diffuse_bounces = max(4, min(32, int(manifest.get("cycles_diffuse_bounces") or 8)))
    if hasattr(scene.cycles, "glossy_bounces"):
        scene.cycles.glossy_bounces = max(4, min(32, int(manifest.get("cycles_glossy_bounces") or 8)))
    if hasattr(scene.cycles, "volume_bounces"):
        scene.cycles.volume_bounces = max(2, min(16, int(manifest.get("cycles_volume_bounces") or 4)))
    if hasattr(scene.cycles, "transmission_bounces"):
        scene.cycles.transmission_bounces = max(1, min(32, int(manifest.get("cycles_transmission_bounces") or 12)))
    if hasattr(scene.cycles, "transparent_max_bounces"):
        scene.cycles.transparent_max_bounces = max(1, min(32, int(manifest.get("cycles_transparent_bounces") or 16)))
    if hasattr(scene.cycles, "caustics_reflective"):
        scene.cycles.caustics_reflective = False
    if hasattr(scene.cycles, "caustics_refractive"):
        scene.cycles.caustics_refractive = False
    if hasattr(scene.cycles, "film_transparent_glass"):
        scene.cycles.film_transparent_glass = True
    if hasattr(scene.cycles, "sample_clamp_indirect"):
        scene.cycles.sample_clamp_indirect = float(manifest.get("cycles_sample_clamp_indirect") or 10.0)

    use_shader_rt = manifest_uses_shader_raytrace(manifest)
    if req_device == "cuda":
        backend_order = ("CUDA", "OPTIX", "METAL", "HIP", "ONEAPI")
    elif req_device == "optix":
        backend_order = ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI")
    elif use_shader_rt and bpy.app.version < (5, 0, 0):
        backend_order = ("CUDA", "OPTIX", "METAL", "HIP", "ONEAPI")
    else:
        backend_order = ("OPTIX", "CUDA", "METAL", "HIP", "ONEAPI")

    cache_key = (req_device, backend_order[0])
    chosen_backend = None
    if req_device != "cpu":
        if backend_cache is not None and cache_key in backend_cache:
            chosen_backend = backend_cache[cache_key]
        else:
            prefs = bpy.context.preferences.addons.get("cycles")
            if prefs is not None:
                cp = prefs.preferences
                for backend in backend_order:
                    try:
                        cp.compute_device_type = backend
                        cp.get_devices()
                        matched = [d for d in cp.devices if d.type == backend]
                        if matched:
                            for d in cp.devices:
                                d.use = (d.type == backend)
                            chosen_backend = backend
                            break
                    except Exception:
                        continue
            if backend_cache is not None:
                backend_cache[cache_key] = chosen_backend

    if chosen_backend is not None:
        if backend_cache is not None and backend_cache.get("_active") != chosen_backend:
            prefs = bpy.context.preferences.addons.get("cycles")
            if prefs is not None:
                cp = prefs.preferences
                try:
                    cp.compute_device_type = chosen_backend
                    cp.get_devices()
                    for d in cp.devices:
                        d.use = (d.type == chosen_backend)
                except Exception:
                    pass
            backend_cache["_active"] = chosen_backend
        scene.cycles.device = "GPU"
        device_used = chosen_backend
    else:
        scene.cycles.device = "CPU"
        device_used = "CPU"

    scene.cycles.use_denoising = denoise
    if denoise and hasattr(scene.cycles, "denoiser"):
        req_denoiser = str(manifest.get("denoiser") or "auto").upper()
        if req_denoiser in ("OPTIX", "OPENIMAGEDENOISE"):
            denoiser_order = (req_denoiser, "OPENIMAGEDENOISE", "OPTIX")
        elif chosen_backend == "OPTIX":
            denoiser_order = ("OPTIX", "OPENIMAGEDENOISE")
        else:
            denoiser_order = ("OPENIMAGEDENOISE", "OPTIX")
        for d_opt in denoiser_order:
            try:
                scene.cycles.denoiser = d_opt
                break
            except Exception:
                pass
        if hasattr(scene.cycles, "denoising_input_passes"):
            try:
                scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            except Exception:
                pass
        if hasattr(scene.cycles, "denoising_prefilter"):
            try:
                scene.cycles.denoising_prefilter = "ACCURATE"
            except Exception:
                pass
        if hasattr(scene.cycles, "denoising_use_gpu"):
            try:
                scene.cycles.denoising_use_gpu = True
            except Exception:
                pass

    return engine_used, device_used


def setup_viewports():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.region_3d.view_perspective = "CAMERA"
                        space.shading.type = "RENDERED"
                        space.overlay.show_floor = False
                        space.overlay.show_axis_x = False
                        space.overlay.show_axis_y = False


def launch_render_window_timer():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return None
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                try:
                    with bpy.context.temp_override(window=win, area=area, region=region):
                        bpy.ops.render.render("INVOKE_DEFAULT")
                except Exception as exc:
                    print(f"KITE_BLENDER_GUI_RENDER_WARN: {exc}", flush=True)
                return None
    return None


def apply_scene_and_output_config(scene, manifest, scene_radius, reuse=False, mat_cache=None, backend_cache=None):
    engine_used, device_used = configure_render_engine(scene, manifest, backend_cache=backend_cache)
    is_cycles = engine_used == "CYCLES"

    apply_materials_and_visibility(scene, manifest, is_cycles, mat_cache=mat_cache)
    configure_camera(
        scene,
        manifest.get("camera") or {},
        scene_radius,
        reuse=reuse,
        look_recipe=manifest.get("look_recipe"),
    )
    configure_world(scene, manifest)
    configure_lights(scene, manifest, scene_radius, reuse=reuse)

    width = max(128, min(7680, int(manifest.get("width") or 1920)))
    height = max(128, min(4320, int(manifest.get("height") or 1080)))
    configure_compositor(scene, manifest, width, height)
    output_format = str(manifest.get("output_format") or "png").lower()
    transparent_bg = bool(manifest.get("transparent_bg", False))
    always_transparent_film = bool(manifest.get("always_transparent_film", False))

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100

    if output_format == "exr":
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "32"
        out_path = manifest.get("output_exr_path") or manifest["output_png_path"]
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = (
            "RGBA" if (transparent_bg or always_transparent_film) else "RGB"
        )
        scene.render.image_settings.color_depth = "8"
        if hasattr(scene.render.image_settings, "compression"):
            scene.render.image_settings.compression = 0 if manifest.get("png_fast") else 15
        out_path = manifest["output_png_path"]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    scene.render.filepath = out_path
    return engine_used, device_used, width, height, out_path


def run_worker_loop(init_manifest_path):
    import time

    with open(init_manifest_path, "r", encoding="utf-8") as fh:
        init_cfg = json.load(fh)

    glb_path = init_cfg["glb_path"]
    base_blend_path = init_cfg.get("base_blend_path")
    scene, base_cached = cmd_load_stage(glb_path, base_blend_path)
    scene_radius = float(scene.get("kite_scene_radius") or 24.0)
    clear_auxiliary_scene_objects(scene)

    mat_cache = {}
    backend_cache = {}
    ready_payload = {
        "base_blend_cached": bool(base_cached),
        "scene_radius": scene_radius,
        "blender_version": bpy.app.version_string,
    }
    print("KITE_WORKER_READY: " + json.dumps(ready_payload), flush=True)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except Exception as exc:
            print("KITE_WORKER_ERR: " + json.dumps({"error": str(exc)}), flush=True)
            continue

        op = cmd.get("op")
        if op == "quit":
            break
        if op == "ping":
            print("KITE_WORKER_PONG", flush=True)
            continue
        if op not in ("render_frame", "render_final"):
            print("KITE_WORKER_ERR: " + json.dumps({"error": f"Unknown op: {op}"}), flush=True)
            continue

        req_id = cmd.get("req_id", 0)
        manifest = cmd.get("manifest") or {}
        t0 = time.perf_counter()
        try:
            engine_used, device_used, width, height, out_path = apply_scene_and_output_config(
                scene,
                manifest,
                scene_radius,
                reuse=True,
                mat_cache=mat_cache,
                backend_cache=backend_cache,
            )
            if op == "render_final" and manifest.get("blend_path"):
                blend_path = manifest["blend_path"]
                os.makedirs(os.path.dirname(blend_path), exist_ok=True)
                bpy.ops.wm.save_as_mainfile(filepath=blend_path)

            bpy.ops.render.render(write_still=True)
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            res_payload = {
                "req_id": req_id,
                "engine_used": f"{engine_used} ({device_used})",
                "device_used": device_used,
                "blender_version": bpy.app.version_string,
                "base_blend_cached": bool(base_cached),
                "width": width,
                "height": height,
                "out_path": out_path,
                "elapsed_ms": elapsed_ms,
            }
            print("KITE_WORKER_FRAME: " + json.dumps(res_payload), flush=True)
        except Exception as exc:
            print(
                "KITE_WORKER_ERR: " + json.dumps({"req_id": req_id, "error": str(exc)}),
                flush=True,
            )


def main():
    args = parse_args()
    if args[0] == "--hello":
        caps = probe_capabilities()
        print("KITE_BLENDER_HELLO: " + json.dumps(caps), flush=True)
        return
    if args[0] == "--worker":
        if len(args) < 2:
            raise RuntimeError("Missing init manifest path after --worker")
        run_worker_loop(args[1])
        return

    manifest_path = args[0]
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    glb_path = manifest["glb_path"]
    base_blend_path = manifest.get("base_blend_path")
    scene, base_cached = cmd_load_stage(glb_path, base_blend_path)
    scene_radius = float(scene.get("kite_scene_radius") or 24.0)

    clear_auxiliary_scene_objects(scene)
    engine_used, device_used, _w, _h, _out_path = apply_scene_and_output_config(
        scene, manifest, scene_radius, reuse=False
    )

    blend_path = manifest["blend_path"]
    os.makedirs(os.path.dirname(blend_path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    meta = {
        "engine_used": f"{engine_used} ({device_used})",
        "device_used": device_used,
        "blender_version": bpy.app.version_string,
        "base_blend_cached": bool(base_cached),
    }
    print("KITE_BLENDER_META: " + json.dumps(meta), flush=True)

    mode = str(manifest.get("mode") or "open_render_window")
    if mode == "headless_png":
        bpy.ops.render.render(write_still=True)
        print("KITE_BLENDER_DONE", flush=True)
    else:
        setup_viewports()
        if mode == "open_render_window":
            bpy.app.timers.register(launch_render_window_timer, first_interval=0.5)


if __name__ == "__main__":
    main()
