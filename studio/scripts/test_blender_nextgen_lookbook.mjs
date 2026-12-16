import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(import.meta.dirname, '..');
const FIXTURES_DIR = path.join(ROOT, 'fixtures');
const DIST_DIR = path.join(ROOT, 'apps', 'shell-tauri', 'dist');
const ARTIFACT_DIR = process.env.KITE_ARTIFACT_DIR || '';
const OUT_DIR =
  process.env.KITE_OUT_DIR ||
  (ARTIFACT_DIR
    ? path.join(ARTIFACT_DIR, 'scratch', 'nextgen_lookbook')
    : path.join(os.tmpdir(), 'kite-nextgen-lookbook'));

const TEST_WIDTH = 640;
const TEST_HEIGHT = 480;
const TEST_SAMPLES = 64;
const TEST_DPI = 150;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function elemOverrides(prefix, map) {
  const out = {};
  for (const [elem, spec] of Object.entries(map)) {
    out[`${prefix}_${elem}`] =
      typeof spec === 'string'
        ? { color_source: 'solid', color_hex: spec }
        : { color_source: 'solid', ...spec };
  }
  return out;
}

function buildVelvetCoralRecipe({ complex = '2HYY' } = {}) {
  const is3Htb = complex === '3HTB';
  return {
    bgSpec: { mode: 'transparent' },
    fovDeg: 20,
    dofEnabled: true,
    dofFstop: is3Htb ? 2.5 : 2.6,
    lookRecipe: {
      schema_version: 1,
      preset_id: is3Htb ? 'nextgen_08_3htb_velvet_coral' : 'nextgen_03_velvet_coral_gold',
      camera: { fov_deg: 20, dof_enabled: true, dof_fstop: is3Htb ? 2.5 : 2.6, macro_dof_scale: 100.0 },
      components: {
        surface: {
          visible: true,
          material_id: 'soft_wax',
          color_source: 'solid',
          color_hex: '#C47262',
          roughness: 0.72,
          diffuse_roughness: 0.56,
          specular_ior_level: 0.18,
          coat_weight: 0.0,
          sheen_weight: 0.52,
          sheen_roughness: 0.42,
          sheen_tint_hex: '#FFD2C2',
          sss_method: 'RANDOM_WALK',
          sss_weight: 0.34,
          sss_depth_angstrom: 1.9,
          sss_radius: [1.05, 0.34, 0.16],
          sss_anisotropy: 0.25,
          cavity_ao: 0.88,
          ao_distance_angstrom: is3Htb ? 6.8 : 6.2,
          ao_shadow_hex: '#36121C',
          ao_preserve_with_sss: true,
          inside_ao_strength: 0.16,
          inside_ao_tint_hex: '#FF9159',
          roughness_variation: 0.08,
          bump_type: 'voronoi',
          bump_strength: 0.05,
          surface_smooth_iterations: 2,
        },
        cartoon: {
          visible: !is3Htb,
          material_id: 'matte_clay',
          color_source: 'solid',
          color_hex: '#DBD5CC',
          roughness: 0.66,
          diffuse_roughness: 0.45,
          specular_ior_level: 0.2,
          coat_weight: 0.0,
          cavity_ao: 0.55,
          ao_shadow_hex: '#7A7068',
        },
        pocket: {
          visible: true,
          material_id: 'matte_clay',
          color_source: 'scene',
          roughness: 0.58,
          diffuse_roughness: 0.35,
          specular_ior_level: 0.22,
          coat_weight: 0.0,
          cavity_ao: 0.32,
        },
        ligand: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 0.92,
          roughness: 0.2,
          anisotropic: 0.55,
          coat_weight: 0.3,
          coat_roughness: 0.06,
          bump_type: 'brushed',
          bump_strength: 0.02,
          cavity_ao: 0.12,
        },
        hbonds: {
          visible: true,
          material_id: 'glow_hbond',
          color_source: 'solid',
          color_hex: '#5CEFE6',
          emission_strength: 2.6,
        },
        metals: {
          visible: true,
          material_id: 'brushed_metal',
          color_source: 'scene',
          metallic: 1.0,
          roughness: 0.14,
        },
      },
      overrides: {
        ...(is3Htb ? {} : { ProteinCartoon_B: { visible: false } }),
        ...elemOverrides('Pocket', { C: '#9C948E', O: '#9E3E44', N: '#47658A', S: '#91805E' }),
        ...elemOverrides('Ligand', { C: '#F4C362', O: '#E85A4F', N: '#5FA8FF' }),
      },
      lighting: {
        rig_id: 'three_point',
        hdri_preset: 'none',
        azimuth_deg: 56,
        elevation_deg: 36,
        key_intensity: is3Htb ? 4.7 : 5.1,
        key_spread_deg: 52,
        key_color_hex: '#FFE6C9',
        fill_ratio: 0.14,
        fill_spread_deg: 130,
        fill_color_hex: '#84B0E6',
        rim_intensity: 9.8,
        rim_spread_deg: 34,
        rim_shape: 'RECTANGLE',
        rim_color_hex: '#FFA466',
        pocket_fill_intensity: is3Htb ? 2.2 : 1.7,
        pocket_light_type: 'SPOT',
        pocket_spread_deg: 40,
        pocket_fill_color_hex: '#FFF3E0',
        softness: 1.0,
        env_strength: 0.07,
        warmth: 0.12,
        pinned_to_world: false,
      },
      world: {
        bg_mode: 'radial',
        bg_center_hex: '#0E162B',
        bg_edge_hex: '#03050A',
        bg_radial_span: 1.32,
        use_blender_backdrop: true,
        view_transform: 'AgX',
        agx_look: 'AgX - Punchy',
        exposure: 1.06,
      },
      compositor: {
        enabled: true,
        fog_glow_threshold: 1.4,
        fog_glow_strength: 0.16,
        fog_glow_size: 0.62,
        vignette_strength: 0.1,
      },
    },
  };
}

function getNextGenShots() {
  return [
    {
      id: '01_alabaster_amber',
      label: 'Alabaster & Amber (Nature SB Editorial Light)',
      file: 'nextgen_01_2HYY_alabaster_amber.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      bgSpec: { mode: 'radial', centerHex: '#F6F4F0', edgeHex: '#E2E6EC', radialRadius: 1.1 },
      fovDeg: 21,
      dofEnabled: true,
      dofFstop: 4.0,
      lookRecipe: {
        schema_version: 1,
        preset_id: 'nextgen_01_alabaster_amber',
        camera: { fov_deg: 21, dof_enabled: true, dof_fstop: 4.0, macro_dof_scale: 100.0 },
        components: {
          surface: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'solid',
            color_hex: '#EFECE6',
            roughness: 0.78,
            diffuse_roughness: 0.55,
            specular_ior_level: 0.18,
            coat_weight: 0.0,
            sheen_weight: 0.3,
            sheen_roughness: 0.45,
            sss_method: 'RANDOM_WALK',
            sss_weight: 0.22,
            sss_depth_angstrom: 1.6,
            sss_radius: [1.0, 0.85, 0.72],
            cavity_ao: 0.82,
            ao_distance_angstrom: 5.8,
            ao_shadow_hex: '#8E8070',
            ao_preserve_with_sss: true,
            inside_ao_strength: 0.15,
            inside_ao_tint_hex: '#FFFDF8',
            fresnel_rim_strength: 0.16,
            fresnel_rim_hex: '#FAF9F6',
            roughness_variation: 0.09,
            bump_type: 'mineral',
            bump_strength: 0.045,
            surface_smooth_iterations: 2,
          },
          cartoon: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'solid',
            color_hex: '#2E5E6E',
            roughness: 0.62,
            diffuse_roughness: 0.48,
            specular_ior_level: 0.22,
            coat_weight: 0.0,
            cavity_ao: 0.65,
            ao_shadow_hex: '#16333D',
            pointiness_strength: 0.12,
          },
          pocket: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'scene',
            roughness: 0.58,
            diffuse_roughness: 0.35,
            specular_ior_level: 0.22,
            coat_weight: 0.0,
            cavity_ao: 0.35,
          },
          ligand: {
            visible: true,
            material_id: 'brushed_metal',
            color_source: 'scene',
            metallic: 0.86,
            roughness: 0.24,
            coat_weight: 0.25,
            coat_roughness: 0.06,
            bump_type: 'brushed',
            bump_strength: 0.02,
            cavity_ao: 0.12,
          },
          hbonds: {
            visible: true,
            material_id: 'glow_hbond',
            color_source: 'solid',
            color_hex: '#1C8C9E',
            emission_strength: 1.4,
          },
          metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene', metallic: 1.0, roughness: 0.14 },
        },
        overrides: {
          ProteinCartoon_B: { visible: false },
          ...elemOverrides('Pocket', { C: '#DBD6CD', O: '#B84A39', N: '#3B5E8C', S: '#B89742' }),
          ...elemOverrides('Ligand', { C: '#D67C1E', O: '#C4382E', N: '#2D63A8' }),
        },
        lighting: {
          rig_id: 'three_point',
          hdri_preset: 'none',
          azimuth_deg: 56,
          elevation_deg: 38,
          key_intensity: 5.8,
          key_spread_deg: 54,
          key_color_hex: '#FFF5E8',
          fill_ratio: 0.16,
          fill_spread_deg: 135,
          fill_color_hex: '#CEE0F5',
          rim_intensity: 4.8,
          rim_spread_deg: 36,
          rim_shape: 'RECTANGLE',
          rim_color_hex: '#FFFFFF',
          softness: 1.0,
          env_strength: 0.34,
          warmth: 0.08,
          pinned_to_world: false,
        },
        world: {
          bg_mode: 'radial',
          use_blender_backdrop: false,
          view_transform: 'AgX',
          agx_look: 'AgX - Medium High Contrast',
          exposure: 1.04,
        },
      },
    },
    {
      id: '02_chalk_cobalt',
      label: 'Editorial Chalk & Cobalt (Cell / JCIM Publication)',
      file: 'nextgen_02_2HYY_chalk_cobalt.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      bgSpec: { mode: 'radial', centerHex: '#FFFFFF', edgeHex: '#EEF2F7', radialRadius: 1.15 },
      fovDeg: 18.5,
      dofEnabled: true,
      dofFstop: 5.6,
      lookRecipe: {
        schema_version: 1,
        preset_id: 'nextgen_02_chalk_cobalt',
        camera: { fov_deg: 18.5, dof_enabled: true, dof_fstop: 5.6, macro_dof_scale: 100.0 },
        components: {
          surface: {
            visible: true,
            material_id: 'vellum_veil',
            color_source: 'solid',
            color_hex: '#CBD8E8',
            opacity: 0.84,
            ghost_rim_power: 2.2,
            roughness: 0.78,
            diffuse_roughness: 0.55,
            specular_ior_level: 0.16,
            coat_weight: 0.0,
            shell_shadow: false,
            surface_smooth_iterations: 2,
          },
          cartoon: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'solid',
            color_hex: '#D4A272',
            roughness: 0.76,
            diffuse_roughness: 0.58,
            specular_ior_level: 0.2,
            coat_weight: 0.0,
            cavity_ao: 0.72,
            ao_chromatic: true,
            pointiness_strength: 0.14,
          },
          pocket: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'scene',
            roughness: 0.64,
            specular_ior_level: 0.22,
            coat_weight: 0.0,
            cavity_ao: 0.3,
          },
          ligand: {
            visible: true,
            material_id: 'porcelain',
            color_source: 'scene',
            roughness: 0.2,
            coat_weight: 0.78,
            coat_roughness: 0.05,
            cavity_ao: 0.24,
          },
          hbonds: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'solid',
            color_hex: '#184785',
            emission_strength: 0.4,
          },
          metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene', metallic: 1.0, roughness: 0.14 },
        },
        overrides: {
          ProteinCartoon_A: { visible: true, color_source: 'solid', color_hex: '#D4A272', ao_shadow_hex: '#8C592C' },
          ProteinCartoon_B: { visible: true, color_source: 'solid', color_hex: '#39658C', ao_shadow_hex: '#193550' },
          ...elemOverrides('Pocket', { C: '#C4CCD6', O: '#C25042', N: '#3D6799', S: '#B89B54' }),
          ...elemOverrides('Ligand', { C: '#117A56', O: '#CF3A32', N: '#23599E' }),
        },
        lighting: {
          rig_id: 'soft_studio',
          hdri_preset: 'none',
          azimuth_deg: 42,
          elevation_deg: 46,
          key_intensity: 5.2,
          key_spread_deg: 72,
          key_color_hex: '#FFFDF9',
          fill_ratio: 0.42,
          fill_spread_deg: 145,
          fill_color_hex: '#DCE8F5',
          rim_intensity: 3.4,
          rim_spread_deg: 42,
          rim_color_hex: '#FFFFFF',
          softness: 1.05,
          env_strength: 0.52,
          warmth: 0.0,
          pinned_to_world: false,
        },
        world: {
          bg_mode: 'radial',
          use_blender_backdrop: false,
          view_transform: 'AgX',
          agx_look: 'AgX - Medium High Contrast',
          exposure: 1.05,
        },
      },
    },
    {
      id: '03_velvet_coral_gold',
      label: 'Velvet Coral & Bioluminescent Gold (Nature Cover)',
      file: 'nextgen_03_2HYY_velvet_coral_gold.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      ...buildVelvetCoralRecipe({ complex: '2HYY' }),
    },
    {
      id: '04_carved_basalt_ember',
      label: 'Carved Basalt & Molten Ember (Science Cover)',
      file: 'nextgen_04_2HYY_carved_basalt_ember.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      bgSpec: { mode: 'transparent' },
      fovDeg: 22,
      dofEnabled: true,
      dofFstop: 2.6,
      lookRecipe: {
        schema_version: 1,
        preset_id: 'nextgen_04_carved_basalt_ember',
        camera: { fov_deg: 22, dof_enabled: true, dof_fstop: 2.6, macro_dof_scale: 100.0 },
        components: {
          surface: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'solid',
            color_hex: '#181C26',
            roughness: 0.64,
            diffuse_roughness: 0.54,
            specular_ior_level: 0.26,
            coat_weight: 0.0,
            sheen_weight: 0.18,
            sheen_tint_hex: '#647694',
            cavity_ao: 0.92,
            ao_distance_angstrom: 6.8,
            ao_shadow_hex: '#050609',
            fresnel_rim_strength: 0.22,
            fresnel_rim_power: 2.8,
            fresnel_rim_hex: '#4D6182',
            pointiness_strength: 0.16,
            pointiness_tint_hex: '#54627A',
            roughness_variation: 0.16,
            roughness_scale: 1.6,
            bump_type: 'mineral',
            bump_strength: 0.11,
            surface_smooth_iterations: 2,
          },
          cartoon: {
            visible: true,
            material_id: 'brushed_metal',
            color_source: 'solid',
            color_hex: '#B8935C',
            metallic: 0.86,
            roughness: 0.42,
            roughness_variation: 0.06,
            anisotropic: 0.62,
            coat_weight: 0.0,
            cavity_ao: 0.45,
            ao_shadow_hex: '#4A3619',
            bump_type: 'brushed',
            bump_strength: 0.025,
          },
          pocket: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'scene',
            roughness: 0.52,
            specular_ior_level: 0.24,
            coat_weight: 0.0,
            cavity_ao: 0.3,
          },
          ligand: {
            visible: true,
            material_id: 'ember_core',
            color_source: 'scene',
            roughness: 0.14,
            coat_weight: 0.92,
            coat_roughness: 0.04,
            ember_core_hex: '#FF1E32',
            ember_power: 2.8,
            emission_strength: 0.9,
            cavity_ao: 0.18,
          },
          hbonds: {
            visible: true,
            material_id: 'glow_hbond',
            color_source: 'solid',
            color_hex: '#FFE0A3',
            emission_strength: 2.2,
          },
          metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene', metallic: 1.0, roughness: 0.14 },
        },
        overrides: {
          ProteinCartoon_B: { visible: false },
          ...elemOverrides('Pocket', { C: '#495160', O: '#9E453B', N: '#48668C', S: '#7A6848' }),
          ...elemOverrides('Ligand', { C: '#9E0B22', O: '#FF2D20', N: '#FFAE42' }),
        },
        lighting: {
          rig_id: 'three_point',
          hdri_preset: 'none',
          azimuth_deg: 58,
          elevation_deg: 32,
          key_intensity: 5.2,
          key_spread_deg: 48,
          key_color_hex: '#FFE4C0',
          fill_ratio: 0.09,
          fill_spread_deg: 130,
          fill_color_hex: '#6B95CC',
          rim_intensity: 10.5,
          rim_spread_deg: 30,
          rim_shape: 'RECTANGLE',
          rim_color_hex: '#9ECEFF',
          pocket_fill_intensity: 1.4,
          pocket_light_type: 'SPOT',
          pocket_spread_deg: 36,
          pocket_fill_color_hex: '#FFE0C4',
          softness: 0.95,
          env_strength: 0.05,
          warmth: 0.06,
          pinned_to_world: false,
        },
        world: {
          bg_mode: 'radial',
          bg_center_hex: '#161B26',
          bg_edge_hex: '#040508',
          bg_radial_span: 1.32,
          use_blender_backdrop: true,
          view_transform: 'AgX',
          agx_look: 'AgX - Punchy',
          exposure: 1.12,
        },
        compositor: {
          enabled: true,
          fog_glow_threshold: 1.3,
          fog_glow_strength: 0.18,
          fog_glow_size: 0.65,
          vignette_strength: 0.12,
        },
      },
    },
    {
      id: '05_cryo_seaglass_copper',
      label: 'Cryo Sea-Glass & Copper Ember (Nature Methods)',
      file: 'nextgen_05_2HYY_cryo_seaglass_copper.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      bgSpec: { mode: 'transparent' },
      fovDeg: 21,
      dofEnabled: true,
      dofFstop: 3.2,
      lookRecipe: {
        schema_version: 1,
        preset_id: 'nextgen_05_cryo_seaglass_copper',
        camera: { fov_deg: 21, dof_enabled: true, dof_fstop: 3.2, macro_dof_scale: 100.0 },
        components: {
          surface: {
            visible: true,
            material_id: 'sea_glass',
            color_source: 'solid',
            color_hex: '#8EDAF0',
            ior: 1.12,
            transmission_weight: 0.92,
            roughness: 0.28,
            coat_weight: 0.22,
            coat_roughness: 0.06,
            sea_glass_center_clear: 0.82,
            sea_glass_edge_mix: 0.88,
            sea_glass_facing_blend: 0.42,
            volume_density: 0.16,
            volume_color_hex: '#66D0E8',
            bump_type: 'mineral',
            bump_strength: 0.025,
            shell_shadow: false,
            surface_smooth_iterations: 2,
          },
          cartoon: {
            visible: true,
            material_id: 'brushed_metal',
            color_source: 'solid',
            color_hex: '#C0D2E2',
            metallic: 0.72,
            roughness: 0.36,
            roughness_variation: 0.05,
            anisotropic: 0.55,
            coat_weight: 0.12,
            cavity_ao: 0.32,
            ao_shadow_hex: '#5D748A',
            bump_type: 'brushed',
            bump_strength: 0.02,
          },
          pocket: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'scene',
            roughness: 0.48,
            coat_weight: 0.0,
            cavity_ao: 0.25,
          },
          ligand: {
            visible: true,
            material_id: 'brushed_metal',
            color_source: 'scene',
            metallic: 0.9,
            roughness: 0.22,
            coat_weight: 0.3,
            coat_roughness: 0.05,
            anisotropic: 0.45,
            cavity_ao: 0.12,
          },
          hbonds: {
            visible: true,
            material_id: 'glow_hbond',
            color_source: 'solid',
            color_hex: '#FFD07A',
            emission_strength: 2.6,
          },
          metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene', metallic: 1.0, roughness: 0.14 },
        },
        overrides: {
          ...elemOverrides('Pocket', { C: '#8EA8BF', O: '#C9665B', N: '#4876B5', S: '#91A28E' }),
          ...elemOverrides('Ligand', { C: '#E26E30', O: '#F24838', N: '#58A6FF' }),
        },
        lighting: {
          rig_id: 'rim_backlit',
          hdri_preset: 'none',
          azimuth_deg: 50,
          elevation_deg: 30,
          key_intensity: 5.0,
          key_spread_deg: 55,
          key_color_hex: '#FFF2E0',
          fill_ratio: 0.2,
          fill_spread_deg: 135,
          fill_color_hex: '#92C7F0',
          rim_intensity: 11.0,
          rim_spread_deg: 32,
          rim_shape: 'RECTANGLE',
          rim_color_hex: '#B3F0FF',
          pocket_fill_intensity: 2.0,
          pocket_light_type: 'SPOT',
          pocket_spread_deg: 40,
          pocket_fill_color_hex: '#FFE4C4',
          softness: 1.0,
          env_strength: 0.12,
          warmth: -0.05,
          pinned_to_world: false,
        },
        world: {
          bg_mode: 'radial',
          bg_center_hex: '#102233',
          bg_edge_hex: '#040910',
          bg_radial_span: 1.32,
          use_blender_backdrop: true,
          view_transform: 'AgX',
          agx_look: 'AgX - Medium High Contrast',
          exposure: 1.08,
        },
        compositor: {
          enabled: true,
          fog_glow_threshold: 1.45,
          fog_glow_strength: 0.15,
          fog_glow_size: 0.62,
          vignette_strength: 0.1,
        },
      },
    },
    {
      id: '06_celadon_jade_ink',
      label: 'Celadon Jade & Graphite Ink (Gallery Mineral Light)',
      file: 'nextgen_06_2HYY_celadon_jade_ink.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      bgSpec: { mode: 'radial', centerHex: '#F3F1EC', edgeHex: '#DDDAD2', radialRadius: 1.1 },
      fovDeg: 18.5,
      dofEnabled: true,
      dofFstop: 4.0,
      lookRecipe: {
        schema_version: 1,
        preset_id: 'nextgen_06_celadon_jade_ink',
        camera: { fov_deg: 18.5, dof_enabled: true, dof_fstop: 4.0, macro_dof_scale: 100.0 },
        components: {
          surface: {
            visible: true,
            material_id: 'soft_wax',
            color_source: 'solid',
            color_hex: '#8AB2A0',
            roughness: 0.54,
            diffuse_roughness: 0.42,
            specular_ior_level: 0.22,
            coat_weight: 0.0,
            sheen_weight: 0.28,
            sheen_tint_hex: '#D6EBE1',
            sss_method: 'RANDOM_WALK',
            sss_weight: 0.34,
            sss_depth_angstrom: 2.0,
            sss_radius: [0.45, 1.0, 0.72],
            sss_anisotropy: 0.22,
            cavity_ao: 0.78,
            ao_distance_angstrom: 6.0,
            ao_shadow_hex: '#244D44',
            ao_preserve_with_sss: true,
            inside_ao_strength: 0.2,
            inside_ao_tint_hex: '#CDE3D6',
            roughness_variation: 0.07,
            bump_type: 'mineral',
            bump_strength: 0.035,
            surface_smooth_iterations: 2,
          },
          cartoon: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'solid',
            color_hex: '#35404E',
            metallic: 0.25,
            roughness: 0.54,
            diffuse_roughness: 0.4,
            coat_weight: 0.0,
            cavity_ao: 0.55,
            ao_shadow_hex: '#171E26',
          },
          pocket: {
            visible: true,
            material_id: 'matte_clay',
            color_source: 'scene',
            roughness: 0.56,
            coat_weight: 0.0,
            cavity_ao: 0.32,
          },
          ligand: {
            visible: true,
            material_id: 'brushed_metal',
            color_source: 'scene',
            metallic: 0.88,
            roughness: 0.24,
            coat_weight: 0.22,
            coat_roughness: 0.06,
            cavity_ao: 0.12,
          },
          hbonds: {
            visible: true,
            material_id: 'glow_hbond',
            color_source: 'solid',
            color_hex: '#1D8FA3',
            emission_strength: 1.5,
          },
          metals: { visible: true, material_id: 'brushed_metal', color_source: 'scene', metallic: 1.0, roughness: 0.14 },
        },
        overrides: {
          ProteinCartoon_B: { visible: false },
          ...elemOverrides('Pocket', { C: '#6B7480', O: '#B85042', N: '#43668E', S: '#8A805B' }),
          ...elemOverrides('Ligand', { C: '#C85A38', O: '#D93B32', N: '#2D64A8' }),
        },
        lighting: {
          rig_id: 'three_point',
          hdri_preset: 'none',
          azimuth_deg: 48,
          elevation_deg: 42,
          key_intensity: 5.4,
          key_spread_deg: 62,
          key_color_hex: '#F8FBFF',
          fill_ratio: 0.26,
          fill_spread_deg: 140,
          fill_color_hex: '#FFF4E6',
          rim_intensity: 5.2,
          rim_spread_deg: 38,
          rim_shape: 'RECTANGLE',
          rim_color_hex: '#E6FFF4',
          softness: 1.0,
          env_strength: 0.4,
          warmth: 0.0,
          pinned_to_world: false,
        },
        world: {
          bg_mode: 'radial',
          use_blender_backdrop: false,
          view_transform: 'AgX',
          agx_look: 'AgX - Medium High Contrast',
          exposure: 1.05,
        },
      },
    },
    {
      id: '07_goodsell_ink_ao',
      label: 'Goodsell Cycles Ink & AO (PDB Illustration Bonus)',
      file: 'nextgen_07_2HYY_goodsell_ink_ao.png',
      complex: '2HYY',
      presetId: 'waxy-sss',
      sceneRadius: 30,
      bgSpec: { mode: 'white' },
      fovDeg: 18.5,
      dofEnabled: false,
      lookRecipe: {
        schema_version: 1,
        preset_id: 'nextgen_07_goodsell_ink_ao',
        camera: { fov_deg: 18.5, dof_enabled: false },
        components: {
          surface: {
            visible: true,
            material_id: 'goodsell_ink',
            color_source: 'solid',
            color_hex: '#9FC8C2',
            cavity_ao: 0.85,
            ao_distance_angstrom: 5.5,
            ao_shadow_hex: '#4A7570',
            outline_hex: '#192230',
            outline_threshold: 0.71,
            goodsell_emission_mix: 0.72,
            surface_smooth_iterations: 2,
          },
          cartoon: {
            visible: true,
            material_id: 'goodsell_ink',
            color_source: 'solid',
            color_hex: '#E4B17D',
            cavity_ao: 0.78,
            ao_distance_angstrom: 4.5,
            ao_shadow_hex: '#945F32',
            outline_hex: '#192230',
            outline_threshold: 0.79,
            goodsell_emission_mix: 0.72,
          },
          pocket: {
            visible: true,
            material_id: 'goodsell_ink',
            color_source: 'scene',
            cavity_ao: 0.65,
            ao_chromatic: true,
            outline_hex: '#192230',
            outline_threshold: 0.75,
            goodsell_emission_mix: 0.75,
          },
          ligand: {
            visible: true,
            material_id: 'goodsell_ink',
            color_source: 'scene',
            cavity_ao: 0.55,
            ao_chromatic: true,
            outline_hex: '#141B26',
            outline_threshold: 0.72,
            goodsell_emission_mix: 0.78,
          },
          hbonds: {
            visible: true,
            material_id: 'goodsell_ink',
            color_source: 'solid',
            color_hex: '#1D7896',
            outline_hex: '#0E3A4D',
            outline_threshold: 0.78,
            goodsell_emission_mix: 0.85,
          },
          metals: {
            visible: true,
            material_id: 'goodsell_ink',
            color_source: 'scene',
            cavity_ao: 0.5,
            outline_hex: '#141B26',
            goodsell_emission_mix: 0.65,
          },
        },
        overrides: {
          ProteinCartoon_B: { visible: false },
          ...elemOverrides('Pocket', { C: '#D7DCE3', O: '#DC6B5E', N: '#6791C7', S: '#CCB368' }),
          ...elemOverrides('Ligand', { C: '#F29D38', O: '#E0483E', N: '#3A74C4' }),
        },
        lighting: {
          rig_id: 'soft_studio',
          hdri_preset: 'none',
          azimuth_deg: 25,
          elevation_deg: 55,
          key_intensity: 4.5,
          key_spread_deg: 140,
          fill_ratio: 0.75,
          fill_spread_deg: 160,
          rim_intensity: 1.0,
          softness: 1.2,
          env_strength: 0.75,
          warmth: 0.0,
          pinned_to_world: false,
        },
        world: {
          bg_mode: 'white',
          use_blender_backdrop: false,
          view_transform: 'Khronos PBR Neutral',
          agx_look: 'None',
          exposure: 1.04,
        },
      },
    },
    {
      id: '08_3htb_velvet_coral_gold',
      label: '3HTB Cutaway · Velvet Coral & Gold',
      file: 'nextgen_08_3HTB_velvet_coral_gold.png',
      complex: '3HTB',
      presetId: 'waxy-sss',
      sceneRadius: 28,
      ...buildVelvetCoralRecipe({ complex: '3HTB' }),
    },
  ];
}

function resolveKiteCliBin() {
  if (process.env.KITE_CLI_BIN && fs.existsSync(process.env.KITE_CLI_BIN)) return process.env.KITE_CLI_BIN;
  const binName = process.platform === 'win32' ? 'kite-cli.exe' : 'kite-cli';
  const localAppData = process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local');
  const candidates = [
    path.join(localAppData, 'KITE-STUDIO-target', 'workspace', 'release', binName),
    path.join(localAppData, 'KITE-STUDIO-target', 'workspace', 'debug', binName),
  ];
  for (const c of candidates) if (fs.existsSync(c)) return c;
  throw new Error(`kite-cli binary not found in ${candidates.join(', ')}`);
}

function resolveChromeBin() {
  for (const c of [
    process.env.CHROME_PATH,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ]) {
    if (c && fs.existsSync(c)) return c;
  }
  throw new Error('Chrome/Edge binary not found');
}

function startRustDaemon(cliExe) {
  return new Promise((resolve, reject) => {
    const proc = spawn(cliExe, ['serve', FIXTURES_DIR, '0', '--web-dir', DIST_DIR], {
      cwd: ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let stdoutBuf = '';
    let settled = false;
    const info = {};
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        try { proc.kill(); } catch {}
        reject(new Error('Timeout waiting for kite-cli serve'));
      }
    }, 20000);
    proc.stdout.on('data', (chunk) => {
      stdoutBuf += chunk.toString('utf8');
      for (const line of stdoutBuf.split(/\r?\n/)) {
        if (line.startsWith('URL=')) info.url = line.slice(4).trim();
        else if (line.startsWith('WS_URL=')) info.wsUrl = line.slice(7).trim();
        else if (line.startsWith('TOKEN=')) info.token = line.slice(6).trim();
      }
      if (!settled && info.url && info.token) {
        settled = true;
        clearTimeout(timer);
        resolve({ proc, ...info });
      }
    });
    proc.stderr.on('data', (chunk) => process.stderr.write(`[kite-studiod] ${chunk}`));
  });
}

class CdpClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.nextId = 1;
    this.pending = new Map();
  }
  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', () => resolve(), { once: true });
      this.ws.addEventListener('error', (e) => reject(new Error(`CDP connect error: ${e.message}`)), { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      let msg;
      try { msg = JSON.parse(String(ev.data)); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const entry = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        clearTimeout(entry.timer);
        if (msg.error) entry.reject(new Error(msg.error.message));
        else entry.resolve(msg.result || {});
      }
    });
  }
  send(method, params = {}, timeoutMs = 300000) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      const timer = setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP timeout for ${method}`));
        }
      }, timeoutMs);
      this.pending.set(id, { method, resolve, reject, timer });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async evaluate(expression, timeoutMs = 300000) {
    const res = await this.send(
      'Runtime.evaluate',
      { expression: String(expression), awaitPromise: true, returnByValue: true },
      timeoutMs
    );
    if (res.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'JS eval failed');
    }
    return res.result ? res.result.value : undefined;
  }
  async close() {
    for (const e of this.pending.values()) clearTimeout(e.timer);
    this.pending.clear();
    if (this.ws && this.ws.readyState <= WebSocket.OPEN) {
      try { this.ws.close(); } catch {}
    }
  }
}

async function launchChromeWithCdp(chromeBin, width = TEST_WIDTH, height = TEST_HEIGHT) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kite-nextgen-chrome-'));
  const proc = spawn(
    chromeBin,
    [
      '--headless=new',
      `--user-data-dir=${userDataDir}`,
      '--remote-debugging-port=0',
      `--window-size=${width},${height}`,
      '--enable-unsafe-webgpu',
      '--ignore-gpu-blocklist',
      '--disable-gpu-sandbox',
      '--no-first-run',
      '--no-default-browser-check',
      'about:blank',
    ],
    { cwd: ROOT, stdio: ['ignore', 'ignore', 'pipe'] }
  );
  const portFile = path.join(userDataDir, 'DevToolsActivePort');
  const deadline = Date.now() + 20000;
  let debugPort = null;
  while (Date.now() < deadline) {
    if (fs.existsSync(portFile)) {
      const p = Number(fs.readFileSync(portFile, 'utf8').trim().split(/\r?\n/)[0]?.trim());
      if (Number.isInteger(p) && p > 0) { debugPort = p; break; }
    }
    await sleep(100);
  }
  if (!debugPort) throw new Error('Timed out reading DevToolsActivePort');
  const resp = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
  const targets = await resp.json();
  const pageTarget = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) || targets[0];
  const cdp = new CdpClient(pageTarget.webSocketDebuggerUrl);
  await cdp.connect();
  await cdp.send('Page.enable');
  await cdp.send('Runtime.enable');
  return {
    cdp,
    async dispose() {
      await cdp.close();
      try { proc.kill(); } catch {}
      await sleep(250);
      try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
    },
  };
}

async function waitForComplexLoaded(cdp, expectedComplex, expectedPreset, timeoutMs = 120000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const st = await cdp.evaluate(`(() => {
      if (window.__KITE_ERROR__) return { fatalError: window.__KITE_ERROR__ };
      return window.__KITE_STUDIO__ ? window.__KITE_STUDIO__.getState() : null;
    })()`);
    if (st?.fatalError) throw new Error(st.fatalError);
    if (
      st &&
      st.studioReady === true &&
      st.complex === expectedComplex &&
      st.preset === expectedPreset &&
      st.triangles > 0 &&
      (st.stage === 'rendering' || st.stage === 'complete')
    ) {
      return st;
    }
    await sleep(200);
  }
  throw new Error(`Timed out waiting for ${expectedComplex} / ${expectedPreset}`);
}

async function measureForegroundStatsInCdp(cdp, pngBase64, isBlenderRadialDark) {
  return await cdp.evaluate(`(async () => {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = reject;
      img.src = 'data:image/png;base64,' + ${JSON.stringify(pngBase64)};
    });
    const w = img.naturalWidth, h = img.naturalHeight;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const data = ctx.getImageData(0, 0, w, h).data;
    const lums = [];
    let clipped = 0;
    let crushed = 0;
    const x0 = Math.floor(w * 0.14), x1 = Math.floor(w * 0.86);
    const y0 = Math.floor(h * 0.10), y1 = Math.floor(h * 0.90);
    const cx = (w - 1) * 0.5, cy = (h - 1) * 0.5;
    const invMaxR = 1 / Math.max(1, Math.hypot(cx, cy));
    for (let y = 0; y < h; y++) {
      const refOff = (y * w + 2) * 4;
      const bgR = data[refOff], bgG = data[refOff + 1], bgB = data[refOff + 2];
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        if (${Boolean(isBlenderRadialDark)}) {
          if (x < x0 || x > x1 || y < y0 || y > y1) continue;
          const u = Math.hypot(x - cx, y - cy) * invMaxR;
          const radialPeak = 24 * (1 - u * 0.7);
          if (Math.max(r, g, b) <= radialPeak + 10) continue;
        } else {
          const diff = Math.max(Math.abs(r - bgR), Math.abs(g - bgG), Math.abs(b - bgB));
          if (diff <= 14) continue;
        }
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lums.push(lum);
        if (Math.max(r, g, b) > 250 || lum > 250) clipped++;
        if (lum < 20) crushed++;
      }
    }
    lums.sort((a, b) => a - b);
    const n = lums.length || 1;
    const sum = lums.reduce((s, v) => s + v, 0);
    const pct = (p) => lums[Math.min(n - 1, Math.floor(p * (n - 1)))] || 0;
    return {
      fg_pixels: lums.length,
      fg_mean_srgb: Number((sum / n).toFixed(1)),
      fg_p50_srgb: Number(pct(0.50).toFixed(1)),
      fg_p90_srgb: Number(pct(0.90).toFixed(1)),
      fg_p99_srgb: Number(pct(0.99).toFixed(1)),
      clipped_pct: Number(((clipped * 100) / n).toFixed(2)),
      crushed_pct: Number(((crushed * 100) / n).toFixed(2)),
    };
  })()`);
}

export { getNextGenShots };

export async function runGalleryPipeline({
  targets,
  width = TEST_WIDTH,
  height = TEST_HEIGHT,
  samples = TEST_SAMPLES,
  dpi = TEST_DPI,
  title = 'Next-Gen Cycles v3 Lookbook',
  outDir = OUT_DIR,
  copyDirs = [],
  metricsPath = path.join(OUT_DIR, 'metrics.json'),
  orderedIds = null,
  mergeExistingMetrics = false,
} = {}) {
  if (!targets || targets.length === 0) {
    throw new Error('runGalleryPipeline requires at least one target shot');
  }
  fs.mkdirSync(outDir, { recursive: true });
  for (const d of copyDirs) fs.mkdirSync(d, { recursive: true });
  fs.mkdirSync(path.dirname(metricsPath), { recursive: true });

  const cliExe = resolveKiteCliBin();
  const chromeBin = resolveChromeBin();
  const daemon = await startRustDaemon(cliExe);
  const session = await launchChromeWithCdp(chromeBin, width, height);
  try {
    const firstComplex = targets[0].complex;
    const firstPreset = targets[0].presetId;
    const launchUrl =
      `${daemon.url}/?daemon=${encodeURIComponent(daemon.url)}` +
      `&token=${encodeURIComponent(daemon.token)}` +
      `&tab=studio&hud=0&complex=${encodeURIComponent(firstComplex)}&preset=${encodeURIComponent(firstPreset)}` +
      `&surfaceQuality=pub&surfaceSmoothness=7` +
      `&width=${width}&height=${height}&samples=4&oidn=0`;
    await session.cdp.send('Page.navigate', { url: launchUrl });
    await waitForComplexLoaded(session.cdp, firstComplex, firstPreset, 120000);
    const caps = await session.cdp.evaluate(`window.__KITE_STUDIO__.refreshBlenderCapabilities(null)`);
    console.log(
      `Blender ${caps?.version} · ${title} (${targets.length} shots @ ${width}x${height}, ${samples} spp, ${dpi} DPI)`
    );

    const stageCache = new Map();
    let existingMetrics = [];
    if (mergeExistingMetrics && fs.existsSync(metricsPath)) {
      try {
        existingMetrics = JSON.parse(fs.readFileSync(metricsPath, 'utf8'));
      } catch {}
    }
    const metricMap = new Map(existingMetrics.map((m) => [m.id, m]));
    let currentComplex = firstComplex;

    for (const target of targets) {
      if (!stageCache.has(target.complex)) {
        if (target.complex !== currentComplex) {
          await session.cdp.evaluate(`window.__KITE_STUDIO__.setComplex(${JSON.stringify(target.complex)})`);
          await session.cdp.evaluate(
            `window.__KITE_STUDIO__.setPreset(${JSON.stringify(target.presetId)}, { applyVisibility: true })`
          );
          await waitForComplexLoaded(session.cdp, target.complex, target.presetId, 120000);
          currentComplex = target.complex;
        }
        const staged = await session.cdp.evaluate(`window.__KITE_STUDIO__.stageCurrentBlenderScene()`);
        stageCache.set(target.complex, staged);
      }

      const staged = stageCache.get(target.complex);
      const specPayload = {
        complexId: target.complex,
        presetId: target.lookRecipe.preset_id,
        width,
        height,
        samples,
        dpi,
        sceneRadius: target.sceneRadius,
        fovDeg: target.fovDeg,
        dofEnabled: target.dofEnabled,
        dofFstop: target.dofFstop ?? null,
        apertureBlades: 7,
        cameraSnapshot: staged.camera,
        bgSpec: target.bgSpec,
        lookRecipe: target.lookRecipe,
      };
      const out = await session.cdp.evaluate(
        `window.__KITE_STUDIO__.renderBlenderGalleryShot(${JSON.stringify(staged.stage_id)}, ${JSON.stringify(specPayload)})`,
        300000
      );
      const pngBuf = Buffer.from(out.pngBase64, 'base64');
      const outPath = path.join(outDir, target.file);
      fs.writeFileSync(outPath, pngBuf);
      for (const dir of copyDirs) {
        fs.writeFileSync(path.join(dir, target.file), pngBuf);
      }

      const isDarkRadial = Boolean(target.lookRecipe.world?.use_blender_backdrop);
      const stats = await measureForegroundStatsInCdp(session.cdp, out.pngBase64, isDarkRadial);
      const row = {
        id: target.id,
        label: target.label,
        complex: target.complex,
        file: target.file,
        engine: out.result?.engine_used || 'UNKNOWN',
        elapsedMs: out.result?.elapsed_ms ?? 0,
        bytes: pngBuf.length,
        width: out.width ?? width,
        height: out.height ?? height,
        ...stats,
      };
      metricMap.set(row.id, row);
      console.log(
        `  [${row.id}] ${row.engine} · ${(row.elapsedMs / 1000).toFixed(2)}s · ` +
          `${(row.bytes / 1024).toFixed(0)} KB · mean=${row.fg_mean_srgb} p50=${row.fg_p50_srgb} p90=${row.fg_p90_srgb} clip=${row.clipped_pct}% crush=${row.crushed_pct}%`
      );
    }

    const order = orderedIds || targets.map((t) => t.id);
    const merged = order.map((id) => metricMap.get(id)).filter(Boolean);
    fs.writeFileSync(metricsPath, JSON.stringify(merged, null, 2), 'utf8');
    console.log(`Metrics saved to ${metricsPath}`);
    return merged;
  } finally {
    await session.dispose();
    try { daemon.proc.kill(); } catch {}
  }
}

async function main() {
  const onlyArg = process.argv.find((a) => a.startsWith('--only='));
  const filters = onlyArg
    ? onlyArg
        .slice('--only='.length)
        .split(',')
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean)
    : [];

  let targets = getNextGenShots();
  if (filters.length > 0) {
    targets = targets.filter((t) =>
      filters.some((f) => t.id.toLowerCase().includes(f) || t.file.toLowerCase().includes(f))
    );
  }
  if (targets.length === 0) {
    throw new Error(`No lookbook shots matched --only=${onlyArg}`);
  }

  await runGalleryPipeline({
    targets,
    width: TEST_WIDTH,
    height: TEST_HEIGHT,
    samples: TEST_SAMPLES,
    dpi: TEST_DPI,
    title: 'Next-Gen Cycles v3 Lookbook',
    outDir: OUT_DIR,
    copyDirs: ARTIFACT_DIR ? [ARTIFACT_DIR] : [],
    metricsPath: path.join(OUT_DIR, 'metrics.json'),
    orderedIds: getNextGenShots().map((s) => s.id),
    mergeExistingMetrics: filters.length > 0,
  });
}

const isMainModule =
  Boolean(process.argv[1]) &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isMainModule) {
  main().catch((err) => {
    console.error('NEXTGEN_LOOKBOOK_FATAL:', err);
    process.exit(1);
  });
}
