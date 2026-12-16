"""Plan 6 Görev 2: hazırlık zincirinin okuduğu LIPDock_Codex dosyalarını bayt bayt package/vendor/lipdock_prep/ altına kopyalar.

Hazırlık ortamında koşar (`~/lipdock_wsl/venv/bin/python`). Bir tune vakası zip'ten geçici klasöre açılır ve
`prepare_judge_case` çalıştırılır; `open` denetim olayları ve `sys.modules` ile LIPDOCK_ROOT altında okunan her dosya
(`__pycache__` ve `artifacts/` hariç, yalnız `src/` ve `tools/`) toplanır, `kite_judge_prep.LIPDOCK_MODULES` ile birleştirilir. MANIFEST girdileri {path, sha256, source}."""
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package"):
    sys.path.insert(0, str(p))

SEEN = set()


def _hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        SEEN.add(str(args[0] if isinstance(args[0], str) else args[0].decode(errors="replace")))


def main():
    sys.addaudithook(_hook)
    import kite_judge_prep as KP
    from kite_judge import manifest
    from kitedock import evalkit
    lroot = KP.LIPDOCK_ROOT.resolve()
    out = ROOT / "package/vendor/lipdock_prep"
    if out.exists():
        raise SystemExit(f"{out} var")
    ident = sorted(evalkit.load_ids("tune"))[0]
    with tempfile.TemporaryDirectory(prefix="kjv_") as tmp:
        tmp = Path(tmp)
        src = tmp / "src"
        src.mkdir()
        with zipfile.ZipFile(ROOT / "data/posebusters_v1/source/posebusters_paper_data.zip") as z:
            for suf in ("protein.pdb", "ligand.sdf"):
                (src / f"{ident}_{suf}").write_bytes(z.read(f"posebusters_benchmark_set/{ident}/{ident}_{suf}"))
        shutil.copytree(KP.CCD_SEED, tmp / "ccd")
        res = KP.prepare_judge_case(src, ident, tmp / "out", ccd_cache=tmp / "ccd")
        if not res["status"].startswith("prepared_"):
            raise SystemExit(f"izleme vakası hazırlanamadı: {res.get('reason')}")
    files = {str(Path(m.__file__).resolve()) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    files |= {str(Path(p).resolve()) for p in SEEN if Path(p).is_absolute() or (Path.cwd() / p).exists()}
    rel = set(KP.LIPDOCK_MODULES)
    for f in files:
        p = Path(f)
        # yalnız kod: LIPDOCK_ROOT/artifacts altındaki CCD önbelleği varlık olarak ayrı paketlenir (Görev 3)
        if p.is_file() and p.is_relative_to(lroot) and "__pycache__" not in p.parts and p.relative_to(lroot).parts[0] in ("src", "tools"):
            rel.add(p.relative_to(lroot).as_posix())
    entries = []
    for r in sorted(rel):
        dst = out / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(lroot / r, dst)
        entries.append(dict(path=r, sha256=manifest.sha256_file(dst), source=str(lroot / r)))
    manifest.write(out / "MANIFEST.json", entries, lipdock_root=str(lroot), trace_case=ident,
                   note="Plan 6 Görev 2: bayt düzeyinde kopya; kaynak değişirse test_vendor_matches_source kalır")
    print(len(entries), "dosya")
    for e in entries:
        print(e["path"])


if __name__ == "__main__":
    main()
