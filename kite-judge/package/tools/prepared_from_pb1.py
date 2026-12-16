"""Plan 6 Görev 6 ve 9: data/prepared_pb1/cases/<id>/ -> kite-judge `prepared/` biçimi (yalnız tune kimlikleri).

Test ve val kimlikleri E_LOCKED. `prep.json` = depodaki result.json ve box_mode=ligand, validated=true, reference_graph_matches=true."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kite_judge.errors import PackageError  # noqa: E402
from kitedock import evalkit  # noqa: E402

FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "reference_ligand.sdf")


def convert(ident, dest):
    if ident in set(evalkit.load_ids("test")) or ident in set(evalkit.load_ids("val")):
        raise PackageError("E_LOCKED", f"{ident} test ya da val kümesinde")
    src, dest = evalkit.CASES / ident, Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for n in FILES:
        shutil.copyfile(src / n, dest / n)
    res = json.loads((src / "result.json").read_text(encoding="utf-8"))
    prep = dict(res, box_mode="ligand", validated=True, reference_graph_matches=True, source=f"data/prepared_pb1/cases/{ident}")
    (dest / "prep.json").write_text(json.dumps(prep, ensure_ascii=False, indent=2), encoding="utf-8")
    (dest / "box.json").write_text(json.dumps(res["box"]), encoding="utf-8")
    return dest


if __name__ == "__main__":
    for i, ident in enumerate(sys.argv[2:]):
        print(convert(ident, Path(sys.argv[1]) / ident))
