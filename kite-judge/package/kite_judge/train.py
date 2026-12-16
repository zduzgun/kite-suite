"""kite-judge train (DESIGN_D 2, R3 isteğe bağlı): Plan 5 hattını mevcut araçların alt komutlarıyla sırayla koşar.

Adımlar: data (MMseqs2 süzgeci; PoseBusters zip'ini okur, TRUBA'da koşmaz), prep, pool, feat, train. Her adımın
çalışma yolu `train_state.json`'a yazılır; `--resume` biten adımları atlar. CCD ön getirme yok (gömülü önbellek)."""
import json
import os
from pathlib import Path

from . import reproduce
from .errors import PackageError

STEPS = ("data", "prep", "pool", "feat", "train")
NAMES = dict(data="data", prep="prep_full", pool="pool_full", feat="feat_full", train="train_full")


def parse_steps(text):
    items = [s.strip() for s in str(text).split(",") if s.strip()]
    bad = sorted(set(items) - set(STEPS))
    if bad or not items:
        raise PackageError("E_INPUT", f"bilinmeyen ya da boş adım: {bad}; geçerli: {','.join(STEPS)}")
    return [s for s in STEPS if s in items]


def _freeze_args(step, st):
    return {"data": ["--name", NAMES["data"]],
            "prep": ["--name", NAMES["prep"], "--data", st.get("data", ""), "--ids", "full"],
            "pool": ["--name", NAMES["pool"], "--prep", st.get("prep", "")],
            "feat": ["--name", NAMES["feat"], "--pool", st.get("pool", "")],
            "train": ["--name", NAMES["train"], "--feat", st.get("feat", ""), "--data", st.get("data", "")]}[step]


def _run_args(step, study, workers):
    if step == "data":
        return ["--study", study, "--threads", workers]
    if step == "train":
        return ["--study", study]
    return ["--study", study, "--workers", workers]


def _link(link, target):
    link = Path(link)
    if not link.exists() and not link.is_symlink():
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(Path(target).resolve(), link)


def default_prepare_dev(ws, pb_zip, workers):
    """Tune kimliklerinin hazırlığı (data adımı tune katman oranlarını evalkit.CASES/<tune>/query.sdf'ten okur). Val'a dokunulmaz."""
    ids = reproduce.tune_ids(ws.root)
    src = ws.out / "_ws/pb_tune"
    reproduce.extract_cases(pb_zip, ids, src)
    return reproduce.prepare_all(ws, ids, src, workers, cases_dir=ws.root / "data/prepared_pb1/cases", log_dir=ws.out / "_ws/logs/prep_tune")


def run_train(ws, *, pdbbind, pb_zip, steps, workers, state_path, prepare_dev=None, log_dir=None):
    state_path = Path(state_path)
    st = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    _link(ws.out / "_ws/PDBbind v2020.R1", pdbbind)                                # kite_judge_common.PDBBIND_SRC = ROOT.parent / ...
    _link(ws.root / "data/posebusters_v1/source/posebusters_paper_data.zip", pb_zip)   # kite_judge_data.PB_ZIP
    log_dir = Path(log_dir or ws.out / "_ws/logs/train")
    for step in STEPS:
        if step not in steps or step in st:
            continue
        if step == "data":
            (prepare_dev or (lambda: default_prepare_dev(ws, pb_zip, workers)))()
        tool = f"tools/kite_judge_{step}.py"
        log = log_dir / f"{step}.log"
        before = set((ws.root / "artifacts").glob(f"*_judge_{NAMES[step]}")) if (ws.root / "artifacts").exists() else set()
        rc = ws.run(ws.kite_python, [tool, "freeze", *_freeze_args(step, st)], log=log)
        new = sorted(set((ws.root / "artifacts").glob(f"*_judge_{NAMES[step]}")) - before)
        if rc or len(new) != 1:
            raise PackageError("E_TRAIN", f"{step} freeze çıkış {rc}, yeni çalışma {len(new)}")
        study = str(new[0])
        for sub, args in (("run", _run_args(step, study, workers)), ("analyze", ["--study", study])):
            rc = ws.run(ws.kite_python, [tool, sub, *args], log=log)
            if rc:
                raise PackageError("E_TRAIN", f"{step} {sub} çıkış {rc}")
        st[step] = study
        state_path.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    return st
