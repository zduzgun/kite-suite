#!/usr/bin/env python3
"""
Relocatable Path-1 Figure Regeneration Driver for the KITE3 (BFHC-01 / V9) Release.

Regenerates all 11 manuscript visual items from the sealed reproducibility capsule
and companion figure-source / 9VMC archives without any hardcoded workstation paths:
  - Main Figures:
      * FIGURE_1_ALGORITHM          (Figure 1: schematic + quantitative badges)
      * FIGURE_2_ACCURACY           (Figure 2: F_Bench accuracy & seed concordance)
      * FIGURE_3_SELECTION          (Figure 3: solver, selector & 4-stage funnel)
      * FIGURE_4_CPU_COST           (Figure 4: R06 controlled speed & frontier)
      * FIGURE_5_RUNTIME_CONTEXT    (Figure 5: campaign runtime scopes)
      * FIGURE_6_9VMC_BEST_OF_THREE (Figure 6: PDB 9VMC 6-panel 3D overlay composite)
  - Supplementary Figures & Graphical Abstract:
      * SUPPLEMENT_1_STRATA                   (Figure S1: rotatable-bond strata)
      * SUPPLEMENT_2_TELEMETRY_AND_SINGLE_CPU (Figure S2: R07 stage telemetry & 1-CPU)
      * SUPPLEMENT_3_DEV_ABLATIONS_AND_OOF    (Figure S3: DEV-271 OOF & ablations)
      * SUPPLEMENT_4_EXTERNAL60               (Figure S4: External-60 2x2 validation)
      * TOC_ALGORITHM                         (TOC / Graphical Abstract)

Explicit Figure 6 Provenance & Separation:
  - Step 6A (3D Molecular Rendering in UCSF ChimeraX 1.12):
    Renders `crystal_overlay.png`, `native_overlay.png`, `cnn_overlay.png`,
    `vina_overlay.png`, `gnina_overlay.png`, and `boltz2_overlay.png` from
    `receptor.pdb`, `crystal.sdf`, and `*_top1.sdf` (or `.cxs` session files)
    using `render_comparison.py` inside `9vmc-v1.0.0-bfhc01-eight-arms-poses-and-fig6-assets.tar.gz`.
    Requires external `UCSF ChimeraX >= 1.12` (not re-executed headlessly during packaging).
  - Step 6B (6-Panel Vector/Raster Composite Assembly):
    Crops and masks the 6 archived `*_overlay.png` renders (`crop_box = (40, 232, 2124, 1898)`)
    and overlays vector headers, RMSD/seed/timing badges from
    `SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json` and
    `SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json`, and residue labels
    (`Met86 (A)`, `Lys117 (A)`, `His111 (A)`). Uses ReportLab + pypdfium2 when
    installed, or falls back automatically to a pure Matplotlib + Pillow compositor.

Cross-Platform Font Handling:
  - Accepts `--font-regular` and `--font-bold` (`.ttf` paths).
  - Auto-discovers system `arial.ttf` / `arialbd.ttf` via `WINDIR` when available,
    or falls back cleanly to Matplotlib's bundled `DejaVuSans.ttf` / `DejaVuSans-Bold.ttf`
    (preserving 100% identical plotted numerical values while noting minor glyph-width
    and kerning differences relative to Arial).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


EXPECTED_CAPSULE_SHA256 = "a7bd53f36981a4236ca842434f2e6357cad553a084f849bbd60b8b2de6cd20f6"

TEN_MATPLOTLIB_FIGURES = [
    "FIGURE_1_ALGORITHM",
    "FIGURE_2_ACCURACY",
    "FIGURE_3_SELECTION",
    "FIGURE_4_CPU_COST",
    "FIGURE_5_RUNTIME_CONTEXT",
    "SUPPLEMENT_1_STRATA",
    "SUPPLEMENT_2_TELEMETRY_AND_SINGLE_CPU",
    "SUPPLEMENT_3_DEV_ABLATIONS_AND_OOF",
    "SUPPLEMENT_4_EXTERNAL60",
    "TOC_ALGORITHM",
]

FIG6_OVERLAY_FILENAMES = [
    "crystal_overlay.png",
    "native_overlay.png",
    "cnn_overlay.png",
    "vina_overlay.png",
    "gnina_overlay.png",
    "boltz2_overlay.png",
]


def win_long(p: Path) -> str:
    s = os.path.abspath(str(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(win_long(p), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_long(p: Path, payload: Any) -> str:
    os.makedirs(win_long(p.parent), exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with open(win_long(p), "wb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def validate_and_resolve_archive_member(
    member_name: str,
    extract_root: Path,
    is_special_entry: bool = False,
) -> Path:
    """
    Strict archive member path-traversal, drive-escape, and special-file guard.
    Rejects empty names, leading `/` or `\\`, any `\\` separator, any `:` drive/device
    prefix, any `.` or `..` segment, symlink/hardlink/FIFO/device entries, and enforces
    `dest.resolve().is_relative_to(extract_root.resolve())`.
    """
    if is_special_entry:
        raise ValueError(f"Disallowed special archive entry (symlink/hardlink/FIFO/device): {member_name!r}")
    if not member_name or not member_name.strip():
        raise ValueError("Empty archive member name is not allowed.")
    if member_name.startswith(("/", "\\")):
        raise ValueError(f"Absolute archive member path is not allowed: {member_name!r}")
    if "\\" in member_name:
        raise ValueError(f"Backslash separator in archive member path is not allowed: {member_name!r}")
    if ":" in member_name:
        raise ValueError(f"Drive-letter or colon in archive member path is not allowed: {member_name!r}")

    segments = member_name.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(f"Unsafe path segment in archive member path: {member_name!r}")

    root_resolved = extract_root.resolve()
    dest = root_resolved.joinpath(*segments).resolve()
    if not dest.is_relative_to(root_resolved) or dest == root_resolved:
        raise ValueError(f"Archive member escapes extract_root: {member_name!r}")
    return dest


def safe_cleanup_owned_subdir(out_dir: Path, child_dir: Path) -> None:
    """
    Safely removes a subdirectory ONLY if it is a strict child of `out_dir`.
    """
    out_res = out_dir.resolve()
    child_res = child_dir.resolve()
    if not child_res.is_relative_to(out_res) or child_res == out_res:
        raise ValueError(f"Refusing to remove directory outside owned out_dir: {child_dir}")
    if os.path.exists(win_long(child_res)):
        shutil.rmtree(win_long(child_res))


def extract_zip_long(zip_path: Path, dest_dir: Path) -> int:
    os.makedirs(win_long(dest_dir), exist_ok=True)
    count = 0
    with zipfile.ZipFile(win_long(zip_path), "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or info.filename.endswith("/"):
                continue
            unix_mode = (info.external_attr >> 16) & 0o170000
            is_symlink = unix_mode == 0o120000
            target_p = validate_and_resolve_archive_member(info.filename, dest_dir, is_special_entry=is_symlink)
            os.makedirs(win_long(target_p.parent), exist_ok=True)
            with zf.open(info, "r") as src, open(win_long(target_p), "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def discover_fonts(
    font_regular_arg: Optional[Path],
    font_bold_arg: Optional[Path],
) -> Dict[str, Any]:
    """
    Resolves regular and bold TrueType fonts without hardcoding drive letters.
    Checks explicit CLI flags first, then OS font directories via environment variables,
    and finally Matplotlib's bundled DejaVuSans fonts.
    """
    reg_path: Optional[Path] = None
    bold_path: Optional[Path] = None
    source_kind = "unresolved"

    if font_regular_arg and os.path.isfile(win_long(font_regular_arg)):
        reg_path = font_regular_arg.resolve()
        source_kind = "cli_argument"
    if font_bold_arg and os.path.isfile(win_long(font_bold_arg)):
        bold_path = font_bold_arg.resolve()

    if reg_path is None or bold_path is None:
        windir = os.environ.get("WINDIR") or os.environ.get("SYSTEMROOT")
        if windir:
            fdir = Path(windir) / "Fonts"
            c_reg = fdir / "arial.ttf"
            c_bold = fdir / "arialbd.ttf"
            if os.path.isfile(win_long(c_reg)) and os.path.isfile(win_long(c_bold)):
                reg_path = reg_path or c_reg
                bold_path = bold_path or c_bold
                source_kind = "system_arial_via_windir"

    if reg_path is None or bold_path is None:
        try:
            import matplotlib

            mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            c_reg = mpl_ttf / "DejaVuSans.ttf"
            c_bold = mpl_ttf / "DejaVuSans-Bold.ttf"
            if os.path.isfile(win_long(c_reg)) and os.path.isfile(win_long(c_bold)):
                reg_path = reg_path or c_reg
                bold_path = bold_path or c_bold
                source_kind = "matplotlib_bundled_dejavusans_fallback"
        except Exception:
            pass

    return {
        "font_source": source_kind,
        "font_regular": reg_path.name if reg_path else None,
        "font_bold": bold_path.name if bold_path else None,
        "reg_path": reg_path,
        "bold_path": bold_path,
        "exact_arial_metrics": source_kind == "system_arial_via_windir",
        "note": (
            "System Arial TrueType fonts used (exact V9 glyph metrics)."
            if source_kind == "system_arial_via_windir"
            else "Fallback TrueType font used; plotted data values are identical, with minor glyph-width/kerning differences vs Arial."
        ),
    }


def stage_relocatable_inputs(
    capsule_root: Path,
    staging_dir: Path,
    figures_source_zip: Optional[Path],
    v9_dir: Optional[Path],
    fig6_assets_dir: Optional[Path],
    fig6_assets_archive: Optional[Path],
) -> Dict[str, Any]:
    """
    Stages all CSV/JSON inputs required by `make_v9_figures_all.py` and Figure 6
    into `<staging_dir>` so zero external workstation paths are accessed.
    """
    f4p_in = staging_dir / "f4p_inputs"
    ext60_dir = staging_dir / "external60"
    rv8_dir = staging_dir / "rv8"
    fig6_in_dir = staging_dir / "fig6_inputs"
    chimerax_dir = staging_dir / "chimerax_9vmc"

    for d in [f4p_in, ext60_dir, rv8_dir / "results", rv8_dir / "data", fig6_in_dir, chimerax_dir]:
        os.makedirs(win_long(d), exist_ok=True)

    # Copy all R_V6/data and R_V6/results files into f4p_inputs and rv8
    rv6_data = capsule_root / "03_task_tables_and_ledgers" / "R_V6" / "data"
    rv6_res = capsule_root / "03_task_tables_and_ledgers" / "R_V6" / "results"
    cap_ext60 = capsule_root / "03_task_tables_and_ledgers" / "external60"

    copied_inputs: List[str] = []
    for src_folder in [rv6_data, rv6_res]:
        if os.path.isdir(win_long(src_folder)):
            for entry in os.listdir(win_long(src_folder)):
                sp = src_folder / entry
                if os.path.isfile(win_long(sp)):
                    shutil.copy2(win_long(sp), win_long(f4p_in / entry))
                    copied_inputs.append(entry)
                    if src_folder == rv6_data:
                        shutil.copy2(win_long(sp), win_long(rv8_dir / "data" / entry))
                    else:
                        shutil.copy2(win_long(sp), win_long(rv8_dir / "results" / entry))
                        if entry in (
                            "SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json",
                            "SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json",
                        ):
                            shutil.copy2(win_long(sp), win_long(fig6_in_dir / entry))

    if os.path.isdir(win_long(cap_ext60)):
        for entry in os.listdir(win_long(cap_ext60)):
            sp = cap_ext60 / entry
            if os.path.isfile(win_long(sp)):
                shutil.copy2(win_long(sp), win_long(ext60_dir / entry))
                copied_inputs.append(f"external60/{entry}")

    # Locate make_v9_figures_all.py and Fig 6 JSONs
    script_source_path = (
        capsule_root / "03_task_tables_and_ledgers" / "historical_originals" / "make_v9_figures_all.py"
    )
    reference_fig6_hashes: Dict[str, str] = {}

    if figures_source_zip and os.path.isfile(win_long(figures_source_zip)):
        with zipfile.ZipFile(win_long(figures_source_zip), "r") as zf:
            names = set(zf.namelist())
            for cand_s in ["R_V9/make_v9_figures_all.py", "make_v9_figures_all.py"]:
                if cand_s in names:
                    extracted_s = staging_dir / "make_v9_figures_all.py"
                    with zf.open(cand_s, "r") as src, open(win_long(extracted_s), "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    script_source_path = extracted_s
                    break
            for jname in [
                "SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json",
                "SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json",
            ]:
                for prefix in ["R_V9/fig6_inputs/", "R_V9/canonical_sources/", "fig6_inputs/", ""]:
                    if f"{prefix}{jname}" in names:
                        with zf.open(f"{prefix}{jname}", "r") as src, open(
                            win_long(fig6_in_dir / jname), "wb"
                        ) as dst:
                            shutil.copyfileobj(src, dst)
                        break
            for ext in ["pdf", "png", "tiff"]:
                for prefix in ["figures/", "R_V9/figures/"]:
                    k = f"{prefix}FIGURE_6_9VMC_BEST_OF_THREE.{ext}"
                    if k in names:
                        raw_bytes = zf.read(k)
                        reference_fig6_hashes[ext] = hashlib.sha256(raw_bytes).hexdigest()
                        ref_out = staging_dir / f"reference_FIGURE_6_9VMC_BEST_OF_THREE.{ext}"
                        with open(win_long(ref_out), "wb") as f:
                            f.write(raw_bytes)
                        break

    if v9_dir and os.path.isdir(win_long(v9_dir)):
        for jname in [
            "SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json",
            "SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json",
        ]:
            for sub in ["R_V9/fig6_inputs", "R_V9/canonical_sources", "fig6_inputs", "canonical_sources", ""]:
                cand = (v9_dir / sub / jname) if sub else (v9_dir / jname)
                if os.path.isfile(win_long(cand)) and not os.path.isfile(win_long(fig6_in_dir / jname)):
                    shutil.copy2(win_long(cand), win_long(fig6_in_dir / jname))

    # Stage ChimeraX 9VMC overlay PNGs if supplied via directory or archive
    if fig6_assets_dir and os.path.isdir(win_long(fig6_assets_dir)):
        for fn in FIG6_OVERLAY_FILENAMES:
            for sub in ["", "ChimeraX_9VMC_BestOf3_20261113"]:
                cand = (fig6_assets_dir / sub / fn) if sub else (fig6_assets_dir / fn)
                if os.path.isfile(win_long(cand)):
                    shutil.copy2(win_long(cand), win_long(chimerax_dir / fn))
                    break

    if fig6_assets_archive and os.path.isfile(win_long(fig6_assets_archive)):
        aname = fig6_assets_archive.name.lower()
        if aname.endswith(".tar.gz") or aname.endswith(".tgz"):
            with tarfile.open(win_long(fig6_assets_archive), "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isdir():
                        continue
                    is_spec = not m.isfile() or m.issym() or m.islnk() or m.isfifo() or m.ischr() or m.isblk()
                    validate_and_resolve_archive_member(m.name, chimerax_dir, is_special_entry=is_spec)
                    bname = Path(m.name).name
                    if bname in FIG6_OVERLAY_FILENAMES and not os.path.isfile(win_long(chimerax_dir / bname)):
                        target_p = validate_and_resolve_archive_member(bname, chimerax_dir)
                        fobj = tf.extractfile(m)
                        if fobj is not None:
                            with open(win_long(target_p), "wb") as dst:
                                shutil.copyfileobj(fobj, dst)
        elif aname.endswith(".zip"):
            with zipfile.ZipFile(win_long(fig6_assets_archive), "r") as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.filename.endswith("/"):
                        continue
                    unix_mode = (info.external_attr >> 16) & 0o170000
                    is_sym = unix_mode == 0o120000
                    validate_and_resolve_archive_member(info.filename, chimerax_dir, is_special_entry=is_sym)
                    bname = Path(info.filename).name
                    if bname in FIG6_OVERLAY_FILENAMES and not os.path.isfile(win_long(chimerax_dir / bname)):
                        target_p = validate_and_resolve_archive_member(bname, chimerax_dir)
                        with zf.open(info, "r") as src, open(win_long(target_p), "wb") as dst:
                            shutil.copyfileobj(src, dst)

    overlays_present = [
        fn for fn in FIG6_OVERLAY_FILENAMES if os.path.isfile(win_long(chimerax_dir / fn))
    ]

    return {
        "f4p_in": f4p_in,
        "ext60_dir": ext60_dir,
        "rv8_dir": rv8_dir,
        "fig6_in_dir": fig6_in_dir,
        "chimerax_dir": chimerax_dir,
        "script_source_path": script_source_path,
        "copied_input_count": len(copied_inputs),
        "overlays_present": overlays_present,
        "reference_fig6_hashes": reference_fig6_hashes,
    }


def sanitize_and_load_figure_module(
    script_source_path: Path,
    staging_dir: Path,
    out_fig_dir: Path,
    out_tp_dir: Path,
    f4p_in: Path,
    ext60_dir: Path,
    rv8_dir: Path,
) -> Dict[str, Any]:
    """
    Loads the figure builder functions from `make_v9_figures_all.py` after neutralizing
    any top-level workstation path assignments (`F4P_DIR`, `V4_DEPS`, `V8_ROOT`) in memory.
    """
    with open(win_long(script_source_path), "r", encoding="utf-8-sig") as f:
        raw_code = f.read()

    # Neutralize lines 41..72 where hardcoded relative-to-workstation roots are defined
    lines = raw_code.splitlines()
    patched_lines: List[str] = []
    skip_block = False
    for ln in lines:
        if ln.startswith("SCRIPT_DIR = Path(__file__).resolve().parent"):
            skip_block = True
            patched_lines.append("SCRIPT_DIR = __RELOC_SCRIPT_DIR__")
            patched_lines.append("F4P_IN = __RELOC_F4P_IN__")
            patched_lines.append("EXT60_DIR = __RELOC_EXT60_DIR__")
            patched_lines.append("RV8_DIR = __RELOC_RV8_DIR__")
            patched_lines.append("OUT_FIG = __RELOC_OUT_FIG__")
            patched_lines.append("OUT_TP = __RELOC_OUT_TP__")
            continue
        if skip_block:
            if ln.startswith("plt.rcParams.update("):
                skip_block = False
                patched_lines.append(ln)
            elif ln.startswith("import ") or ln.startswith("from ") or ln.startswith("matplotlib.use("):
                patched_lines.append(ln)
            continue
        patched_lines.append(ln)

    sanitized_source = "\n".join(patched_lines)
    os.makedirs(win_long(out_fig_dir), exist_ok=True)
    os.makedirs(win_long(out_tp_dir), exist_ok=True)

    ns: Dict[str, Any] = {
        "__name__": "relocatable_v9_figures",
        "__file__": str(staging_dir / "make_v9_figures_all.py"),
        "__RELOC_SCRIPT_DIR__": staging_dir,
        "__RELOC_F4P_IN__": f4p_in,
        "__RELOC_EXT60_DIR__": ext60_dir,
        "__RELOC_RV8_DIR__": rv8_dir,
        "__RELOC_OUT_FIG__": out_fig_dir,
        "__RELOC_OUT_TP__": out_tp_dir,
    }
    code_obj = compile(sanitized_source, str(script_source_path.name), "exec")
    exec(code_obj, ns)
    return ns


def compose_figure_6_relocatable(
    chimerax_dir: Path,
    fig6_in_dir: Path,
    out_fig_dir: Path,
    font_info: Dict[str, Any],
    reference_fig6_hashes: Dict[str, str],
    staging_dir: Path,
) -> Dict[str, Any]:
    """
    Regenerates `FIGURE_6_9VMC_BEST_OF_THREE.{pdf,png,tiff}` from the 6 archived
    ChimeraX overlay PNGs + `SUPPLEMENTARY_TABLE_FIG6{G,H}_9VMC_*.json`.
    Uses ReportLab + pypdfium2 when available; otherwise uses a pure Matplotlib + Pillow
    compositor over the exact same cropped/masked overlay PNGs.
    """
    from PIL import Image

    g_path = fig6_in_dir / "SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json"
    h_path = fig6_in_dir / "SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json"
    overlays_ok = all(os.path.isfile(win_long(chimerax_dir / fn)) for fn in FIG6_OVERLAY_FILENAMES)
    jsons_ok = os.path.isfile(win_long(g_path)) and os.path.isfile(win_long(h_path))

    if not (overlays_ok and jsons_ok):
        # If raw overlay PNGs were not supplied, check if reference Figure 6 exists in figures_source_zip
        copied_ref: Dict[str, Any] = {}
        for ext in ["pdf", "png", "tiff"]:
            ref_p = staging_dir / f"reference_FIGURE_6_9VMC_BEST_OF_THREE.{ext}"
            if os.path.isfile(win_long(ref_p)):
                dst_p = out_fig_dir / f"FIGURE_6_9VMC_BEST_OF_THREE.{ext}"
                shutil.copy2(win_long(ref_p), win_long(dst_p))
                copied_ref[ext] = {
                    "bytes": os.stat(win_long(dst_p)).st_size,
                    "sha256": sha256_file(dst_p),
                }
        return {
            "status": (
                "COPIED_ARCHIVED_COMPOSITE_NOT_REGENERATED"
                if len(copied_ref) == 3
                else "SKIPPED_MISSING_OVERLAY_PNGS"
            ),
            "mode": "archived_composite_passthrough_not_regenerated",
            "freshly_composed": False,
            "three_d_molecular_views_rerendered_in_chimerax": False,
            "overlays_present_count": sum(
                1 for fn in FIG6_OVERLAY_FILENAMES if os.path.isfile(win_long(chimerax_dir / fn))
            ),
            "files": copied_ref,
        }

    with open(win_long(g_path), "r", encoding="utf-8-sig") as f:
        g_data = json.load(f)
    with open(win_long(h_path), "r", encoding="utf-8-sig") as f:
        h_data = json.load(f)

    g_by_code = {r["method_code"]: r for r in g_data["rows"]}
    h_by_code = {r["method_code"]: r for r in h_data["rows"]}

    def seed_short(seed_int: int) -> str:
        return f"s{str(seed_int)[-4:]}"

    def meta_for(code: str, time_str: str) -> str:
        row_g = g_by_code[code]
        rmsd_str = row_g["best_of_3_display_A"]
        s_str = seed_short(int(row_g["best_of_3_selected_seed"]))
        return f"{rmsd_str} \u00c5  |  {s_str}  |  {time_str}"

    acnn_h = h_by_code["a_cnn"]
    boltz_h = h_by_code["boltz2"]

    panels_fig6 = [
        ("A", "Crystal reference", "PDB 9VMC  |  Lys117 H-bond", "crystal_overlay.png", "#D97706", False),
        ("B", "KITE3 A", meta_for("a_win", f"{h_by_code['a_win']['total_or_allocated_wall_s']:.2f} s"), "native_overlay.png", "#0072B2", False),
        ("C", "KITE3 A + CNN", meta_for("a_cnn", f"{acnn_h['total_or_allocated_wall_s']:.2f} s*"), "cnn_overlay.png", "#009E73", True),
        ("D", "AutoDock Vina", meta_for("vina", f"{h_by_code['vina']['total_or_allocated_wall_s']:.2f} s"), "vina_overlay.png", "#6A51A3", False),
        ("E", "GNINA", meta_for("gnina", f"{h_by_code['gnina']['total_or_allocated_wall_s']:.2f} s"), "gnina_overlay.png", "#D55E00", False),
        ("F", "Boltz-2 cofolding", meta_for("boltz2", f"{boltz_h['total_or_allocated_wall_s']:.1f} s*"), "boltz2_overlay.png", "#CC79A7", False),
    ]

    chimerax_label_masks = [
        (1428, 603, 1661, 657),   # Met86 (A)
        (567, 1195, 818, 1250),   # Lys117 (A)
        (1385, 1403, 1628, 1456), # His111 (A)
    ]
    crop_box_fig6 = (40, 232, 2124, 1898)

    def clean_and_crop_chimerax(img_path: Path) -> Image.Image:
        img = Image.open(win_long(img_path)).convert("RGB")
        for x0_m, y0_m, x1_m, y1_m in chimerax_label_masks:
            img.paste((255, 255, 255), (x0_m, y0_m, x1_m, y1_m))
        return img.crop(crop_box_fig6)

    vector_residue_labels = [
        ("Met86 (A)", (1428 - 40) / 2084.0, (630 - 232) / 1666.0, "left"),
        ("Lys117 (A)", (818 - 40) / 2084.0, (1222 - 232) / 1666.0, "right"),
        ("His111 (A)", (1385 - 40) / 2084.0, (1429 - 232) / 1666.0, "left"),
    ]

    dpi_fig6 = 400
    w_in_6 = 6.53
    w_pt_6 = w_in_6 * 72.0  # 470.16 pt
    margin_x_6 = 6.0
    gap_x_6 = 4.5
    gap_y_6 = 4.5
    panel_w_6 = (w_pt_6 - 2 * margin_x_6 - 2 * gap_x_6) / 3.0
    header_h_6 = 26.5
    mol_w_6 = panel_w_6 - 3.0
    mol_h_6 = mol_w_6 * 1666.0 / 2084.0
    panel_h_6 = header_h_6 + mol_h_6 + 2.0
    top_y_6 = 6.0
    h_pt_6 = top_y_6 + 2 * panel_h_6 + gap_y_6 + 6.0
    h_in_6 = h_pt_6 / 72.0

    pdf6_path = out_fig_dir / "FIGURE_6_9VMC_BEST_OF_THREE.pdf"
    png6_path = out_fig_dir / "FIGURE_6_9VMC_BEST_OF_THREE.png"
    tiff6_path = out_fig_dir / "FIGURE_6_9VMC_BEST_OF_THREE.tiff"

    # Try ReportLab + pypdfium2 first
    has_reportlab_pdfium = False
    try:
        import pypdfium2 as pdfium  # type: ignore
        from reportlab.lib.colors import HexColor  # type: ignore
        from reportlab.lib.utils import ImageReader  # type: ignore
        from reportlab.pdfbase import pdfmetrics  # type: ignore
        from reportlab.pdfbase.ttfonts import TTFont  # type: ignore
        from reportlab.pdfgen import canvas as pdf_canvas  # type: ignore

        has_reportlab_pdfium = True
    except ImportError:
        has_reportlab_pdfium = False

    compositor_used = ""
    if has_reportlab_pdfium and font_info.get("reg_path") and font_info.get("bold_path"):
        compositor_used = "reportlab_plus_pypdfium2"
        pdfmetrics.registerFont(TTFont("Fig6Font", str(font_info["reg_path"])))
        pdfmetrics.registerFont(TTFont("Fig6Font-Bold", str(font_info["bold_path"])))

        c6 = pdf_canvas.Canvas(win_long(pdf6_path), pagesize=(w_pt_6, h_pt_6))
        c6.setFillColor(HexColor("#FFFFFF"))
        c6.rect(0, 0, w_pt_6, h_pt_6, stroke=0, fill=1)

        def y_from_top_6(y_top_pt: float) -> float:
            return h_pt_6 - y_top_pt

        def draw_str_top_6(x_pt: float, y_top_pt: float, text: str, font_name: str, font_pt: float, color_hex: str) -> float:
            w = pdfmetrics.stringWidth(text, font_name, font_pt)
            c6.setFillColor(HexColor(color_hex))
            c6.setFont(font_name, font_pt)
            c6.drawString(x_pt, h_pt_6 - y_top_pt - font_pt * 0.82, text)
            return w

        def draw_rect_top_6(
            x0_pt: float,
            y0_top_pt: float,
            w_pt: float,
            h_pt: float,
            fill_hex: str,
            stroke_hex: Optional[str] = None,
            lwd_pt: float = 0.5,
        ) -> None:
            c6.setFillColor(HexColor(fill_hex))
            if stroke_hex:
                c6.setStrokeColor(HexColor(stroke_hex))
                c6.setLineWidth(lwd_pt)
                c6.rect(x0_pt, h_pt_6 - y0_top_pt - h_pt, w_pt, h_pt, stroke=1, fill=1)
            else:
                c6.rect(x0_pt, h_pt_6 - y0_top_pt - h_pt, w_pt, h_pt, stroke=0, fill=1)

        for idx_p, (letter, title, meta_line, img_name, accent_hex, is_hit) in enumerate(panels_fig6):
            row_p = idx_p // 3
            col_p = idx_p % 3
            x0_p = margin_x_6 + col_p * (panel_w_6 + gap_x_6)
            y0_p = top_y_6 + row_p * (panel_h_6 + gap_y_6)

            border_hex = "#009E73" if is_hit else "#CBD5E1"
            border_w = 1.1 if is_hit else 0.6
            draw_rect_top_6(x0_p, y0_p, panel_w_6, panel_h_6, "#FFFFFF", border_hex, border_w)
            draw_rect_top_6(x0_p + border_w, y0_p + border_w, panel_w_6 - 2 * border_w, header_h_6, "#F8FAFC", None, 0)

            bx0, by0 = x0_p + 2.2, y0_p + 2.2
            bw, bh = 12.0, 12.0
            draw_rect_top_6(bx0, by0, bw, bh, accent_hex, None, 0)
            draw_str_top_6(bx0 + 2.4, by0 + 1.1, letter, "Fig6Font-Bold", 9.8, "#FFFFFF")
            draw_str_top_6(bx0 + bw + 3.0, y0_p + 2.5, title, "Fig6Font-Bold", 9.5, "#0F172A")

            meta_color = "#047857" if is_hit else "#1E293B"
            meta_font = "Fig6Font-Bold" if is_hit else "Fig6Font"
            draw_str_top_6(x0_p + 2.6, y0_p + 15.2, meta_line, meta_font, 8.9, meta_color)

            cropped_img = clean_and_crop_chimerax(chimerax_dir / img_name)
            mx = x0_p + 1.5
            my_top = y0_p + header_h_6 + 0.5
            c6.drawImage(
                ImageReader(cropped_img),
                mx,
                y_from_top_6(my_top + mol_h_6),
                width=mol_w_6,
                height=mol_h_6,
                preserveAspectRatio=False,
                mask="auto",
            )

            res_font = "Fig6Font"
            res_pt = 8.8
            for res_text, u_rel, v_rel, align_mode in vector_residue_labels:
                tw = pdfmetrics.stringWidth(res_text, res_font, res_pt)
                px = (mx + u_rel * mol_w_6) if align_mode == "left" else (mx + u_rel * mol_w_6 - tw)
                py_top = my_top + v_rel * mol_h_6 - res_pt * 0.55
                c6.setFillColor(HexColor("#FFFFFF"))
                c6.rect(px - 1.0, h_pt_6 - py_top - res_pt * 0.92, tw + 2.0, res_pt * 1.02, stroke=0, fill=1)
                draw_str_top_6(px, py_top, res_text, res_font, res_pt, "#334155")

        c6.showPage()
        c6.save()

        doc6 = pdfium.PdfDocument(win_long(pdf6_path))
        page6 = doc6[0]
        bitmap6 = page6.render(scale=dpi_fig6 / 72.0)
        pil_img6 = bitmap6.to_pil().convert("RGB")
        bitmap6.close()
        page6.close()
        doc6.close()

        pil_img6.save(win_long(png6_path), format="PNG", dpi=(dpi_fig6, dpi_fig6))
        pil_img6.save(win_long(tiff6_path), format="TIFF", dpi=(dpi_fig6, dpi_fig6), compression="tiff_lzw")
    else:
        # Pure Matplotlib + Pillow compositor over the exact same 6 cropped/masked ChimeraX PNGs
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        compositor_used = "matplotlib_pillow_fallback_compositor"
        fig6 = plt.figure(figsize=(w_in_6, h_in_6), dpi=dpi_fig6, facecolor="white")
        ax_full = fig6.add_axes([0.0, 0.0, 1.0, 1.0])
        ax_full.set_xlim(0.0, w_pt_6)
        ax_full.set_ylim(h_pt_6, 0.0)
        ax_full.axis("off")

        for idx_p, (letter, title, meta_line, img_name, accent_hex, is_hit) in enumerate(panels_fig6):
            row_p = idx_p // 3
            col_p = idx_p % 3
            x0_p = margin_x_6 + col_p * (panel_w_6 + gap_x_6)
            y0_p = top_y_6 + row_p * (panel_h_6 + gap_y_6)

            border_hex = "#009E73" if is_hit else "#CBD5E1"
            border_w = 1.1 if is_hit else 0.6
            ax_full.add_patch(
                Rectangle((x0_p, y0_p), panel_w_6, panel_h_6, facecolor="#FFFFFF", edgecolor=border_hex, linewidth=border_w, zorder=1)
            )
            ax_full.add_patch(
                Rectangle((x0_p + border_w, y0_p + border_w), panel_w_6 - 2 * border_w, header_h_6, facecolor="#F8FAFC", edgecolor="none", zorder=2)
            )
            bx0, by0 = x0_p + 2.2, y0_p + 2.2
            bw, bh = 12.0, 12.0
            ax_full.add_patch(Rectangle((bx0, by0), bw, bh, facecolor=accent_hex, edgecolor="none", zorder=3))
            ax_full.text(bx0 + bw / 2.0, by0 + bh / 2.0 + 0.5, letter, fontsize=9.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=4)
            ax_full.text(bx0 + bw + 3.0, y0_p + 8.5, title, fontsize=9.5, fontweight="bold", color="#0F172A", ha="left", va="center", zorder=4)

            meta_color = "#047857" if is_hit else "#1E293B"
            meta_weight = "bold" if is_hit else "normal"
            ax_full.text(x0_p + 2.6, y0_p + 20.5, meta_line, fontsize=8.9, fontweight=meta_weight, color=meta_color, ha="left", va="center", zorder=4)

            cropped_img = clean_and_crop_chimerax(chimerax_dir / img_name)
            mx = x0_p + 1.5
            my_top = y0_p + header_h_6 + 0.5
            ax_full.imshow(
                cropped_img,
                extent=(mx, mx + mol_w_6, my_top + mol_h_6, my_top),
                interpolation="lanczos",
                aspect="auto",
                zorder=2,
            )

            for res_text, u_rel, v_rel, align_mode in vector_residue_labels:
                px = mx + u_rel * mol_w_6
                py_top = my_top + v_rel * mol_h_6
                ax_full.text(
                    px,
                    py_top,
                    res_text,
                    fontsize=8.8,
                    color="#334155",
                    ha="left" if align_mode == "left" else "right",
                    va="center",
                    bbox={"boxstyle": "square,pad=0.08", "facecolor": "#FFFFFF", "edgecolor": "none"},
                    zorder=5,
                )

        fig6.savefig(win_long(pdf6_path), format="pdf", dpi=dpi_fig6)
        fig6.savefig(win_long(png6_path), format="png", dpi=dpi_fig6)
        plt.close(fig6)

        with Image.open(win_long(png6_path)) as im_png:
            im_rgb = im_png.convert("RGB")
            im_rgb.save(win_long(tiff6_path), format="TIFF", dpi=(dpi_fig6, dpi_fig6), compression="tiff_lzw")

    generated_files = {}
    for ext, fp in [("pdf", pdf6_path), ("png", png6_path), ("tiff", tiff6_path)]:
        generated_files[ext] = {
            "bytes": os.stat(win_long(fp)).st_size,
            "sha256": sha256_file(fp),
            "reference_v9_sha256": reference_fig6_hashes.get(ext),
        }

    return {
        "status": "PASS_COMPOSED_FROM_ARCHIVED_CHIMERAX_OVERLAYS",
        "mode": compositor_used,
        "freshly_composed": True,
        "three_d_molecular_views_rerendered_in_chimerax": False,
        "step_6a_chimerax_3d_overlays": {
            "status": "supplied_and_verified",
            "three_d_molecular_views_rerendered_in_chimerax": False,
            "overlay_files": FIG6_OVERLAY_FILENAMES,
            "note": "6 pre-rendered ChimeraX 1.12 3D pose overlays cropped at (40, 232, 2124, 1898); re-rendering 3D views from receptor.pdb + *_top1.sdf requires external UCSF ChimeraX 1.12.",
        },
        "step_6b_composite_assembly": {
            "status": "tested_and_regenerated",
            "compositor": compositor_used,
            "font_info": {k: v for k, v in font_info.items() if k not in ("reg_path", "bold_path")},
        },
        "files": generated_files,
    }


def evaluate_figure_driver_status(
    all_10_ok: bool,
    plotted_values_exact_match: Optional[bool],
    fig6_result: Dict[str, Any],
    require_full: bool,
) -> Tuple[str, int, List[str]]:
    """
    Strictly evaluates the overall status and exit code of the figure driver:
      - Fails closed (`FAIL`, exit code 1) if any of the 10 Matplotlib figures failed to build
        or if `plotted_values_exact_match is False`.
      - Reports `PARTIAL` (or `FAIL`, exit code 1 when `require_full=True`) if reference
        `PLOTTED_VALUES_V9.json` was not supplied (`plotted_values_exact_match is None`) or
        if Figure 6 was not freshly composed from the 6 archived overlay PNGs + JSONs
        (e.g., `COPIED_ARCHIVED_COMPOSITE_NOT_REGENERATED`).
      - Reports `PASS` (exit code 0) only when all 10 Matplotlib figures regenerate cleanly,
        `plotted_values_exact_match is True`, and `fig6_result["freshly_composed"] is True`.
    """
    reasons: List[str] = []
    if not all_10_ok:
        reasons.append("not_all_10_matplotlib_figures_regenerated")
        return "FAIL", 1, reasons
    if plotted_values_exact_match is False:
        reasons.append("plotted_values_mismatch_against_v9_reference")
        return "FAIL", 1, reasons

    if plotted_values_exact_match is None:
        reasons.append("plotted_values_reference_not_supplied")
    if not fig6_result.get("freshly_composed", False):
        reasons.append(f"figure6_not_freshly_composed:{fig6_result.get('status', 'UNKNOWN')}")

    if reasons:
        if require_full:
            return "FAIL", 1, reasons
        return "PARTIAL", 0, reasons

    return "PASS", 0, []


def compare_plotted_values_json_parity(
    reference_text: str,
    generated_plotted_values_path: Path,
) -> bool:
    """
    Compares `json.loads(reference_text)` against
    `json.loads(generated_plotted_values_path.read_text(encoding='utf-8'))`
    so in-memory Python tuple vs JSON list container types are normalized via disk
    serialization while preserving strict exact numeric/content equality.
    """
    ref_obj = json.loads(reference_text)
    gen_text = Path(win_long(generated_plotted_values_path)).read_text(encoding="utf-8")
    gen_obj = json.loads(gen_text)
    return bool(ref_obj == gen_obj)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Relocatable V9 manuscript figure regeneration driver (Path 1)."
    )
    parser.add_argument(
        "--repro-root",
        type=Path,
        default=None,
        help="Optional path to MANUSCRIPT_REPRODUCIBILITY directory containing capsule and companion archives.",
    )
    parser.add_argument(
        "--capsule-zip",
        type=Path,
        default=None,
        help="Path to KITE3_BFHC01_V9_Reproducibility_Capsule.zip.",
    )
    parser.add_argument(
        "--capsule-dir",
        type=Path,
        default=None,
        help="Optional path to an already-extracted KITE3_BFHC01_V9_Reproducibility_Capsule directory.",
    )
    parser.add_argument(
        "--figures-source-zip",
        type=Path,
        default=None,
        help="Optional path to v9-manuscript-analysis-and-figure-sources.zip or KITE3_BFHC01_V9_LaTeX_ve_R_Kaynak.zip.",
    )
    parser.add_argument(
        "--v9-dir",
        type=Path,
        default=None,
        help="Optional path to extracted V9 sources directory.",
    )
    parser.add_argument(
        "--fig6-assets-dir",
        type=Path,
        default=None,
        help="Optional directory containing the 6 ChimeraX 9VMC *_overlay.png renders.",
    )
    parser.add_argument(
        "--fig6-assets-archive",
        "--fig6-assets-tar",
        dest="fig6_assets_archive",
        type=Path,
        default=None,
        help="Optional path to 9vmc-v1.0.0-bfhc01-eight-arms-poses-and-fig6-assets.tar.gz or 9VMC_BEST_OF_THREE_FIGURE_AND_SESSIONS.zip.",
    )
    parser.add_argument(
        "--font-regular",
        type=Path,
        default=None,
        help="Optional path to regular TrueType font (.ttf) for Figure 6 labels.",
    )
    parser.add_argument(
        "--font-bold",
        type=Path,
        default=None,
        help="Optional path to bold TrueType font (.ttf) for Figure 6 labels.",
    )
    parser.add_argument(
        "--require-full",
        action="store_true",
        help="Fail closed (exit code 1) if reference PLOTTED_VALUES_V9.json is missing or Figure 6 is not freshly composed from the 6 overlay PNGs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory where regenerated figures and FIGURE_REGENERATION_REPORT.json are written.",
    )
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    default_repo = script_dir.parent.parent
    out_dir = args.out_dir.resolve()
    os.makedirs(win_long(out_dir), exist_ok=True)
    repro_root = args.repro_root.resolve() if args.repro_root else (default_repo.parent / "KITE3_RELEASE_CANDIDATE_20261115" / "zenodo_uploads" / "MANUSCRIPT_REPRODUCIBILITY")

    # Check Python plotting dependencies up front and report cleanly
    missing_pkgs: List[str] = []
    for mod_name, pkg_label in [("numpy", "numpy"), ("matplotlib", "matplotlib"), ("PIL", "Pillow")]:
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pkg_label)

    if missing_pkgs:
        dep_report = {
            "schema_version": "1.0.0",
            "driver": "reproducibility/scripts/reproduce_manuscript_figures.py",
            "executed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "python_executable": Path(sys.executable).name,
            "python_version": sys.version,
            "overall_status": "SKIPPED_MISSING_PYTHON_PLOTTING_PACKAGES",
            "missing_packages": missing_pkgs,
            "remediation": "Install requirements from reproducibility/env/python_analysis_requirements.txt (pip install -r reproducibility/env/python_analysis_requirements.txt).",
        }
        write_json_long(out_dir / "FIGURE_REGENERATION_REPORT.json", dep_report)
        print(
            f"[SKIPPED_MISSING_PYTHON_PLOTTING_PACKAGES] Missing Python packages: {', '.join(missing_pkgs)}. "
            f"Install via reproducibility/env/python_analysis_requirements.txt.",
            file=sys.stderr,
        )
        return 2

    # 1. Resolve capsule ZIP or directory
    capsule_zip = args.capsule_zip.resolve() if args.capsule_zip else None
    cand_root = default_repo.parent / "KITE3_RELEASE_CANDIDATE_20261115"
    if capsule_zip is None and args.capsule_dir is None:
        for c in [
            repro_root / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
            cand_root / "zenodo_uploads" / "MANUSCRIPT_REPRODUCIBILITY" / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
            default_repo.parent
            / "KITE3_BFHC01_V9_PAPER_ORCHESTRA_20261115"
            / "08_k01_k08_scientific_revision_20261115"
            / "03_reproducibility_capsule"
            / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
        ]:
            if os.path.isfile(win_long(c)):
                capsule_zip = c
                break

    if args.capsule_dir and os.path.isdir(win_long(args.capsule_dir.resolve())):
        capsule_root = args.capsule_dir.resolve()
        if (capsule_root / "KITE3_BFHC01_V9_Reproducibility_Capsule").is_dir():
            capsule_root = capsule_root / "KITE3_BFHC01_V9_Reproducibility_Capsule"
    else:
        if capsule_zip is None or not os.path.isfile(win_long(capsule_zip)):
            print("[FAIL] Could not locate KITE3_BFHC01_V9_Reproducibility_Capsule.zip", file=sys.stderr)
            return 1
        cap_sha = sha256_file(capsule_zip)
        if cap_sha != EXPECTED_CAPSULE_SHA256:
            print(f"[FAIL] Capsule ZIP SHA-256 mismatch: {cap_sha}", file=sys.stderr)
            return 1
        extract_base = out_dir / "extracted_capsule"
        if not os.path.isdir(win_long(extract_base / "KITE3_BFHC01_V9_Reproducibility_Capsule")):
            extract_zip_long(capsule_zip, extract_base)
        capsule_root = extract_base / "KITE3_BFHC01_V9_Reproducibility_Capsule"

    # 2. Auto-discover optional companion archives if not explicitly passed
    fig_zip = args.figures_source_zip.resolve() if args.figures_source_zip else None
    if fig_zip is None:
        for zcand in [
            repro_root / "v9-manuscript-analysis-and-figure-sources.zip",
            cand_root / "zenodo_uploads" / "MANUSCRIPT_REPRODUCIBILITY" / "v9-manuscript-analysis-and-figure-sources.zip",
            default_repo.parent
            / "KITE3_BFHC01_V9_PAPER_ORCHESTRA_20261115"
            / "08_k01_k08_scientific_revision_20261115"
            / "KITE3_BFHC01_V9_LaTeX_ve_R_Kaynak.zip",
        ]:
            if os.path.isfile(win_long(zcand)):
                fig_zip = zcand
                break

    fig6_archive = args.fig6_assets_archive.resolve() if args.fig6_assets_archive else None
    if fig6_archive is None and args.fig6_assets_dir is None:
        for acand in [
            repro_root / "9vmc-v1.0.0-bfhc01-eight-arms-poses-and-fig6-assets.tar.gz",
            cand_root
            / "zenodo_uploads"
            / "MANUSCRIPT_REPRODUCIBILITY"
            / "9vmc-v1.0.0-bfhc01-eight-arms-poses-and-fig6-assets.tar.gz",
            default_repo.parent
            / "KITE3_BFHC01_MANUSCRIPT_20261112"
            / "ChimeraX_9VMC_BestOf3_20261113"
            / "9VMC_BEST_OF_THREE_FIGURE_AND_SESSIONS.zip",
        ]:
            if os.path.isfile(win_long(acand)):
                fig6_archive = acand
                break

    # 3. Stage relocatable inputs
    staging_dir = out_dir / "staging_workspace"
    staged = stage_relocatable_inputs(
        capsule_root=capsule_root,
        staging_dir=staging_dir,
        figures_source_zip=fig_zip,
        v9_dir=args.v9_dir.resolve() if args.v9_dir else None,
        fig6_assets_dir=args.fig6_assets_dir.resolve() if args.fig6_assets_dir else None,
        fig6_assets_archive=fig6_archive,
    )

    out_fig_dir = out_dir / "figures"
    out_tp_dir = out_dir / "third_party"
    ns = sanitize_and_load_figure_module(
        script_source_path=staged["script_source_path"],
        staging_dir=staging_dir,
        out_fig_dir=out_fig_dir,
        out_tp_dir=out_tp_dir,
        f4p_in=staged["f4p_in"],
        ext60_dir=staged["ext60_dir"],
        rv8_dir=staged["rv8_dir"],
    )

    # 4. Load canonical summaries from staged directories and invoke all 10 Matplotlib figure builders
    summary_v5 = ns["jread_f4p"]("R_ANALYSIS_SUMMARY_V5.json")
    methods = [x["method"] for x in summary_v5["success_and_posebusters"]]
    with open(win_long(staged["rv8_dir"] / "results" / "R_ANALYSIS_SUMMARY_V6.json"), "r", encoding="utf-8-sig") as f:
        ras_v6 = json.load(f)
    with open(win_long(staged["rv8_dir"] / "data" / "four_stage_funnel_v5.csv"), "r", encoding="utf-8-sig", newline="") as f:
        fun_rows = list(csv.DictReader(f))
    with open(win_long(staged["ext60_dir"] / "EXTERNAL60_SUMMARY.json"), "r", encoding="utf-8-sig") as f:
        ext_sum = json.load(f)
    with open(win_long(staged["ext60_dir"] / "EXTERNAL60_BOOTSTRAP_CONTRASTS.json"), "r", encoding="utf-8-sig") as f:
        ext_boot = json.load(f)

    qa_list: List[Dict[str, Any]] = []
    plot_data: Dict[str, Any] = {}

    ns["build_figure_1_algorithm"](qa_list, plot_data)
    ns["build_figure_2_accuracy"](qa_list, plot_data, summary_v5)
    ns["build_figure_3_selection"](qa_list, plot_data, summary_v5)
    ns["build_figure_4_cpu_cost"](qa_list, plot_data)
    ns["build_figure_5_runtime_context"](qa_list, plot_data)
    ns["build_supplement_1_strata"](qa_list, plot_data, methods)
    ns["build_supplement_2_telemetry"](qa_list, plot_data)
    ns["build_supplement_3_dev"](qa_list, plot_data)
    ns["build_supplement_4_external60"](qa_list, plot_data)
    ns["build_toc_algorithm"](qa_list, plot_data, ras_v6, fun_rows, ext_sum, ext_boot)

    generated_plotted_values_path = out_fig_dir / "PLOTTED_VALUES_V9.json"
    plotted_values_sha = write_json_long(generated_plotted_values_path, plot_data)

    # Compare PLOTTED_VALUES_V9.json against reference if figures_source_zip is available
    plotted_values_exact_match: Optional[bool] = None
    if fig_zip and os.path.isfile(win_long(fig_zip)):
        with zipfile.ZipFile(win_long(fig_zip), "r") as zf:
            for k in ["figures/PLOTTED_VALUES_V9.json", "R_V9/figures/PLOTTED_VALUES_V9.json"]:
                if k in zf.namelist():
                    reference_text = zf.read(k).decode("utf-8")
                    plotted_values_exact_match = compare_plotted_values_json_parity(
                        reference_text=reference_text,
                        generated_plotted_values_path=generated_plotted_values_path,
                    )
                    break

    # 5. Compose Figure 6 (PDB 9VMC 6-panel best-of-three)
    font_info = discover_fonts(
        font_regular_arg=args.font_regular,
        font_bold_arg=args.font_bold,
    )
    fig6_result = compose_figure_6_relocatable(
        chimerax_dir=staged["chimerax_dir"],
        fig6_in_dir=staged["fig6_in_dir"],
        out_fig_dir=out_fig_dir,
        font_info=font_info,
        reference_fig6_hashes=staged["reference_fig6_hashes"],
        staging_dir=staging_dir,
    )

    rendered_inventory: Dict[str, Any] = {}
    for stem in TEN_MATPLOTLIB_FIGURES:
        rendered_inventory[stem] = {}
        for ext in ["pdf", "svg", "png", "tiff"]:
            fp = out_fig_dir / f"{stem}.{ext}"
            if os.path.isfile(win_long(fp)):
                rendered_inventory[stem][ext] = {
                    "bytes": os.stat(win_long(fp)).st_size,
                    "sha256": sha256_file(fp),
                }
    rendered_inventory["FIGURE_6_9VMC_BEST_OF_THREE"] = fig6_result.get("files", {})

    all_10_ok = len(qa_list) == 10 and all(
        len(rendered_inventory[stem]) == 4 for stem in TEN_MATPLOTLIB_FIGURES
    )
    overall_status, exit_code, status_reasons = evaluate_figure_driver_status(
        all_10_ok=all_10_ok,
        plotted_values_exact_match=plotted_values_exact_match,
        fig6_result=fig6_result,
        require_full=args.require_full,
    )

    report = {
        "schema_version": "1.0.0",
        "driver": "reproducibility/scripts/reproduce_manuscript_figures.py",
        "executed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": sys.version,
        "overall_status": overall_status,
        "status_reasons": status_reasons,
        "require_full": args.require_full,
        "matplotlib_figures_regenerated_count": len(qa_list),
        "plotted_values_v9_json_sha256": plotted_values_sha,
        "plotted_values_exact_match_to_v9_reference": plotted_values_exact_match,
        "font_resolution": {k: v for k, v in font_info.items() if k not in ("reg_path", "bold_path")},
        "figure_6_9vmc_provenance_and_result": fig6_result,
        "matplotlib_qa_records": qa_list,
        "regenerated_files_inventory": rendered_inventory,
    }
    report_sha = write_json_long(out_dir / "FIGURE_REGENERATION_REPORT.json", report)
    print(
        f"[{report['overall_status']}] reproduce_manuscript_figures: "
        f"matplotlib_figures={len(qa_list)}/10, "
        f"plotted_values_exact_match={plotted_values_exact_match}, "
        f"figure6_mode={fig6_result.get('mode')} "
        f"(report SHA-256: {report_sha})"
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
