"""Plan 5 Görev 3 pilot protokolü: dondurma, aday yapılandırması, ızgara seçimi ve kapı (eval_venv ya da boltz_venv;
GPU yok).

Kaynak: ADR-K2-15 ve `docs/PLAN5_FINETUNE.md` Görev 3. Eşikler (K2) 28.10.2026'da donduruldu; bu araç onları ve pilotun
geri kalan kurallarını pilot başlamadan `protocol_freeze.json` olarak yazar. Hiçbir kural sonuca bakılarak değiştirilmez.

Pilot akışı (sıra bağlayıcıdır):
 1. Eğitim (MN5): her formülasyon (T1, T2) için `GRID`'in dört ayarı, `train_ids_ok2.txt` üzerinde, `TRAIN` kuralıyla.
 2. Seçim (dev'e bakmadan): her ağırlık ve taban, doğrulama bölmesinde (`val_ids_ok2.txt`) aynı formülasyonla
    `tools/ft_eval.py` ile ölçülür (`SELECT`). Bozuk koşu elenir (`BROKEN`); kalanlardan sigma başına çıktı/girdi
    oranlarının ortalaması en küçük olan seçilir; eşitlikte küçük öğrenme hızı, sonra EMA açık.
 3. Dev (dizüstü, formülasyon başına bir bakış; önce T1 sonra T2): `make-config` ile `kite2_v1` artı ağırlık,
    `tools/kite2_run.py --ids splits/dev_ids.txt --seed 20261201`, `tools/pilot_report.py` satırları, `check`.
 4. Karar: başarı sayısı büyük olan formülasyon (eşitlikte T1); sayısı >= 117 ise Görev 4, değilse DUR ve kullanıcıyla
    konuş. Seçimde iki formülasyon da elenirse dev'e bakılmaz ve pilot geçmemiş sayılır.

  ft_pilot_gate.py freeze --out artifacts/<damga>_plan5_pilot_freeze
  ft_pilot_gate.py grid-args --freeze F --task K         (K = 0..7; tools/mn5/ft_pilot_array.slurm kullanır)
  ft_pilot_gate.py make-config --weights WEIGHTS_DIR --out RUN/config.json
  ft_pilot_gate.py select --freeze F --formulation T1 --eval E.json [E2.json ...] --train-report R1.json [R2 ...]
  ft_pilot_gate.py check --freeze F --rows REP/rows_ARM.tsv --arm ARM --look N --config RUN/config.json
"""
import argparse
import ast
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

PILOT_SEED = 20261201
GATE_MIN = 117  # ADR-K2-15: F2c 111 artı 6; eşitlik (111) ve 116'ya kadar geçmez
F2C_EXPECTED = 111
F2C_ROWS = ROOT / "artifacts/20261022T065252Z_dev_gate_kite2_v1/report_s20261201/rows_kite2_v1.tsv"
F2C_ARM = "kite2_v1"
DEV_LOOK_LIMIT = 12
PILOT_LOOKS = {"T1": 1, "T2": 2}  # pilot en çok iki bakış; sayaç 0'dan başlar (docs/STATE.md)
FORMULATIONS = ("T1", "T2")
TIE_FORMULATION = "T1"
BASE_CONFIG = ROOT / "configs/kite2_v1.json"
DATA = ROOT / "artifacts/20261028T175549Z_ft_frame_scan"
TRAIN_IDS = DATA / "train_ids_ok2.txt"
VAL_IDS = DATA / "val_ids_ok2.txt"
# DEV_TUNED: pilot ızgarası (Plan 5 Görev 3; en çok 4 ayar, öğrenme hızı ve EMA). ADR-K2-18 (kullanıcı, 16.11.2026,
# dev'e ve pilot sonucuna bakılmadan): EMA her ayarda açık, öğrenme hızı üç düzey (kaynak tepe 1e-3'ün 3 ile 30 kat altı),
# 1e-4 EMA kapalı kontrol. Önceki ızgara (ADR-K2-17): {1e-4, 3e-4} x EMA {açık, kapalı}.
GRID = ({"lr": 3e-5, "ema": True}, {"lr": 1e-4, "ema": True}, {"lr": 3e-4, "ema": True}, {"lr": 1e-4, "ema": False})
TRAIN = {
    "multiplicity": 32,  # kaynak `diffusion_multiplicity`; bellek yetmezse 16 (sapma makbuza yazılır)
    "warmup": 1000,  # kaynak `lr_warmup_no_steps`
    "ema_decay": 0.999,  # kaynak
    "seed": 20261201,
    "gpu_hours_per_run": 40,  # 8 koşu en çok 320; pilot bütçesi 500 (kalan: ortam, önbellek, ölçüm, seçim)
    "max_epochs": 4,
    "steps_rule": "adım = en küçük(taban(40 x 3600 / ölçülen adım süresi s), 4 x |train_ids_ok2|); her koşu tek GPU, "
                  "adımda bir kompleks; adım süresi pilot eğitimden önce aynı düzende (çokluk 32) 200 adımla ölçülür "
                  "ve makbuza yazılır; 8 koşunun hepsi aynı adım sayısıyla koşar",
}
SELECT = {"tool": "tools/ft_eval.py", "ids": "val_ids_ok2.txt", "sigmas": [0.5, 2.0, 8.0, 32.0], "n_noise": 4,
          "seed": 20261201, "score": "sigma başına ratio (çıktı/girdi RMS) ortalaması, her sigma eşit ağırlık; küçük iyi",
          "tie": "küçük öğrenme hızı, sonra EMA açık"}
BROKEN = ("eğitim tamamlanmadı (steps_done < steps_requested) ya da kayıp sonlu değil",
          "n_frame_error > 0 (A2 sonrası listede çerçeve hatası beklenmez)",
          "doğrulamada atlanan kompleks var (skipped > 0)",
          "doğrulama skoru tabanın skorundan küçük değil (ince ayar tutulan bölmede gürültü gidermeyi iyileştirmedi)")
# Seçim ölçüsünün (`ft_eval.py`) kullandığı `ft_train.py` tanımları: değişirse `select` ve `check` reddeder.
# Sınıfın tamamı değil yöntemleri: eğitim döngüsü ve ölçekleme (`Batcher.step`, ön yükleme) değişebilir.
FT_FUNCTIONS = ("training_coords", "check_frame", "center_on_fixed", "ligand_loss", "Batcher.__init__",
                "Batcher.inputs", "Batcher.noise", "Batcher.denoise")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate_files() -> list[str]:
    import dev_gate
    extra = ("configs/kite2_v1.json", "tools/ft_pilot_gate.py", "tools/ft_eval.py", str(F2C_ROWS.relative_to(ROOT)),
             str(TRAIN_IDS.relative_to(ROOT)), str(VAL_IDS.relative_to(ROOT)))
    return list(dev_gate.FROZEN_FILES) + list(extra)


def source_hashes(path: Path, names=FT_FUNCTIONS) -> dict:
    """Adlandırılmış tanımların (`ad` ya da `Sınıf.yöntem`) kaynak metninin SHA256'sı (içe aktarmadan; torch gerekmez)."""
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    defs = (ast.FunctionDef, ast.ClassDef)
    found = {}
    for n in tree.body:
        if isinstance(n, defs):
            found[n.name] = ast.get_source_segment(text, n)
            if isinstance(n, ast.ClassDef):
                found.update({f"{n.name}.{m.name}": ast.get_source_segment(text, m) for m in n.body
                              if isinstance(m, ast.FunctionDef)})
    found = {k: v for k, v in found.items() if k in names}
    missing = set(names) - set(found)
    if missing:
        raise SystemExit(f"E_FREEZE: {path} içinde bulunamadı: {sorted(missing)}")
    return {k: hashlib.sha256(found[k].encode()).hexdigest() for k in names}


def success_count(rows: dict, ids, arm: str, seed: int = PILOT_SEED) -> int:
    """DESIGN bölüm 6 başarısı (status ok, RMSD <= 2 Å, PB geçerli); satırı olmayan görev başarısız."""
    from kite2.eval.baselines import success_pb
    return sum(bool(rows.get((i, arm, seed)) is not None and success_pb(rows[(i, arm, seed)])) for i in ids)


def read_rows(path) -> dict:
    from kite2.eval.kite2_rows import read_tsv
    return {k: row for k, (row, _) in read_tsv(Path(path)).items()}


def dev_ids() -> list[str]:
    import dev_gate
    return dev_gate.dev_ids()


def freeze(out: Path) -> dict:
    ids = dev_ids()
    f2c = success_count(read_rows(F2C_ROWS), ids, F2C_ARM)
    if f2c != F2C_EXPECTED:
        raise SystemExit(f"E_FREEZE: F2c tohum {PILOT_SEED} başarı sayısı {f2c} != {F2C_EXPECTED}")
    doc = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plan_ref": "docs/PLAN5_FINETUNE.md Görev 3; ADR-K2-15 (K1, K2)",
        "gate": {"metric": "dev 228 vaka, tohum 20261201: status ok, RMSD <= 2 Å (mapped), PoseBusters geçerli; "
                           "satırı olmayan görev başarısız", "seed": PILOT_SEED, "dev_n_cases": len(ids),
                 "f2c_count": f2c, "f2c_rows": str(F2C_ROWS.relative_to(ROOT)), "min_count": GATE_MIN,
                 "rule": f"en iyi formülasyonun sayısı >= {GATE_MIN} ise geçer (Görev 4); değilse DUR",
                 "formulation_choice": f"büyük sayı; eşitlikte {TIE_FORMULATION}"},
        "dev_looks": {"limit_total": DEV_LOOK_LIMIT, "pilot": PILOT_LOOKS, "counter_before_pilot": 0,
                      "order": "T1 sonra T2; seçimde elenen formülasyon bakış harcamaz"},
        "formulations": list(FORMULATIONS),
        "grid": list(GRID),
        "train": TRAIN,
        "select": SELECT,
        "broken_run": list(BROKEN),
        "dev_eval_flow": ["ft_pilot_gate.py make-config --weights W --out RUN/config.json",
                          "kite2_run.py --ids splits/dev_ids.txt --config RUN/config.json --seed 20261201 --out RUN",
                          "pilot_report.py --runs RUN --arms ARM --out REP (eval_venv)",
                          "ft_pilot_gate.py check --freeze F --rows REP/rows_ARM.tsv --arm ARM --look N "
                          "--config RUN/config.json",
                          "dizüstü, başka GPU işi yokken; motor ayarları kite2_v1 ile aynı, yalnız ağırlık alanları"],
        "data": {"train_ids": str(TRAIN_IDS.relative_to(ROOT)), "val_ids": str(VAL_IDS.relative_to(ROOT)),
                 "n_train": len(TRAIN_IDS.read_text(encoding="utf-8").split()),
                 "n_val": len(VAL_IDS.read_text(encoding="utf-8").split())},
        "frozen_sha256": {f: sha256_file(ROOT / f) for f in gate_files()},
        "ft_train_source_sha256": source_hashes(ROOT / "tools/ft_train.py"),
        "recorded_sha256": {f: sha256_file(ROOT / f) for f in ("tools/ft_train.py", "tools/ft_cache.py",
                                                              "tools/ft_data.py")},
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol_freeze.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


def frozen_changes(doc: dict) -> list[str]:
    changed = [f for f, h in doc["frozen_sha256"].items() if sha256_file(ROOT / f) != h]
    now = source_hashes(ROOT / "tools/ft_train.py")
    changed += [f"tools/ft_train.py:{k}" for k, h in doc["ft_train_source_sha256"].items() if now[k] != h]
    return changed


def make_config(weights: Path) -> dict:
    """`kite2_v1` ayarları aynen, yalnız ağırlık alanları (Plan 5: `configs/kite2_v2.json` bu biçimdedir)."""
    weights = Path(weights).resolve()
    sd = weights / "state_dict.pt"
    got = sha256_file(sd)
    receipt = json.loads((weights / "receipt.json").read_text(encoding="utf-8"))
    if receipt["files"]["state_dict.pt"]["sha256"] != got:
        raise SystemExit(f"E_WEIGHTS: {sd} SHA256 makbuzla uyuşmuyor")
    cfg = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    if "weights_cache" in cfg or "weights_sha256" in cfg:
        raise SystemExit("E_CONFIG: taban yapılandırma ağırlık alanı içermemeli")
    cfg.update(weights_cache=str(weights), weights_sha256=got)
    return cfg


def protocol_errors(doc: dict, eval_docs: list, reports: dict, formulation: str) -> list[str]:
    """Seçim girdileri dondurulmuş protokole uyuyor mu? Uymayan her durum bir hata metni."""
    err = []
    sel, tr = doc["select"], doc["train"]
    n_val = doc["data"]["n_val"]
    for e in eval_docs:
        a = e["args"]
        if a["formulation"] != formulation:
            err.append(f"değerlendirme formülasyonu {a['formulation']}")
        if [float(x) for x in a["sigmas"].split(",")] != [float(x) for x in sel["sigmas"]]:
            err.append(f"sigma ızgarası {a['sigmas']}")
        if a["n_noise"] != sel["n_noise"] or a["seed"] != sel["seed"] or a.get("limit") is not None:
            err.append(f"n_noise/seed/limit {a['n_noise']}/{a['seed']}/{a.get('limit')}")
        if Path(a["ids"]).name != Path(doc["data"]["val_ids"]).name or e["n"] != n_val:
            err.append(f"doğrulama listesi {a['ids']} ({e['n']} / {n_val} kompleks)")
    steps = {r["steps_requested"] for r in reports.values()}
    if len(steps) > 1:
        err.append(f"koşuların adım sayısı farklı: {sorted(steps)}")
    grid = {(g["lr"], g["ema"]) for g in doc["grid"]}
    for w, r in reports.items():
        if (r["lr"], bool(r["ema"])) not in grid:
            err.append(f"{w}: ızgarada olmayan ayar lr {r['lr']} EMA {r['ema']}")
        if r["warmup"] != tr["warmup"] or r["seed"] != tr["seed"] or r["multiplicity"] not in (tr["multiplicity"], 16):
            err.append(f"{w}: ısınma/tohum/çokluk {r['warmup']}/{r['seed']}/{r['multiplicity']}")
        if Path(r["inputs"]["ids"]).name != Path(doc["data"]["train_ids"]).name:
            err.append(f"{w}: eğitim listesi {r['inputs']['ids']}")
    return err


def config_errors(cfg: dict) -> list[str]:
    """Dev koşusunun yapılandırması `kite2_v1` artı yalnız ağırlık alanları mı?"""
    v1 = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    err = [f"{k}: {cfg.get(k)!r} != {v!r}" for k, v in v1.items() if cfg.get(k) != v]
    extra = set(cfg) - set(v1) - {"weights_cache", "weights_sha256"}
    if extra:
        err.append(f"fazla alan: {sorted(extra)}")
    if not cfg.get("weights_sha256"):
        err.append("weights_sha256 yok")
    return err


def select(evals: dict, reports: dict, formulation: str) -> dict:
    """Izgara seçimi (dev'e bakmadan). `evals`: ft_eval.py çıktısı (taban dahil bütün ağırlıklar, `results` alanı
    birleşik); `reports`: ağırlık klasörü -> train_report.json. Dönüş: skorlar, elenenler ve seçilen."""
    def score(res):
        r = [res["by_sigma"][str(float(s))]["ratio"] for s in SELECT["sigmas"]]
        return sum(r) / len(r)

    if "base" not in evals:
        raise SystemExit("E_SELECT: taban (base) değerlendirmesi yok")
    base = score(evals["base"])
    rows = []
    for w, rep in reports.items():
        if rep["formulation"] != formulation:
            raise SystemExit(f"E_SELECT: {w} formülasyonu {rep['formulation']} != {formulation}")
        res = evals.get(w)
        why = []
        if rep["steps_done"] < rep["steps_requested"] or rep["loss"]["last_k_median"] is None:
            why.append("tamamlanmadı")
        elif rep["loss"]["last_k_median"] != rep["loss"]["last_k_median"]:
            why.append("kayıp sonlu değil")
        if rep.get("n_frame_error", 0) > 0:
            why.append("çerçeve hatası")
        s = None
        if res is None:
            why.append("doğrulama yok")
        else:
            if res.get("skipped", 0) > 0:
                why.append("doğrulamada atlanan kompleks")
            s = score(res)
            if not s < base:
                why.append("tabandan iyi değil")
        rows.append(dict(weights=w, lr=rep["lr"], ema=bool(rep["ema"]), score=s, broken=why))
    ok = [r for r in rows if not r["broken"]]
    best = min(ok, key=lambda r: (r["score"], r["lr"], not r["ema"])) if ok else None
    return dict(formulation=formulation, base_score=base, candidates=rows, selected=best)


def grid_args(doc: dict, task: int) -> list[str]:
    """Pilot eğitim dizisinin `task`. öğesi (0 ile 7): formülasyon `task // |GRID|`, ayar `task % |GRID|`.
    Değerler dondurulmuş belgeden okunur; `--steps` ölçümden gelir ve ayrıca verilir."""
    grid, forms, tr = doc["grid"], doc["formulations"], doc["train"]
    if not 0 <= task < len(grid) * len(forms):
        raise SystemExit(f"E_TASK: {task} aralık dışında (0 ile {len(grid) * len(forms) - 1})")
    g = grid[task % len(grid)]
    args = ["--formulation", forms[task // len(grid)], "--lr", repr(g["lr"]), "--warmup", str(tr["warmup"]),
            "--multiplicity", str(tr["multiplicity"]), "--seed", str(tr["seed"]), "--ids", doc["data"]["train_ids"]]
    return args + ([] if g["ema"] else ["--no-ema"])


def check(freeze_path: Path, rows_path: Path, arm: str, look: int, config_path: Path) -> dict:
    doc = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    if not 1 <= look <= doc["dev_looks"]["limit_total"]:
        raise SystemExit(f"E_LOOK: bakış {look} sınır dışında")
    changed = frozen_changes(doc)
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cfg_err = config_errors(cfg)
    ids = dev_ids()
    k = success_count(read_rows(rows_path), ids, arm, doc["gate"]["seed"])
    return dict(arm=arm, look=look, seed=doc["gate"]["seed"], n_cases=len(ids), count=k,
                f2c_count=doc["gate"]["f2c_count"], min_count=doc["gate"]["min_count"],
                passes=bool(k >= doc["gate"]["min_count"] and not changed and not cfg_err),
                frozen_files_changed=changed, config_errors=cfg_err, weights_sha256=cfg.get("weights_sha256"),
                rows=str(rows_path), rows_sha256=sha256_file(rows_path))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    m = sub.add_parser("make-config")
    m.add_argument("--weights", required=True)
    m.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--freeze", required=True)
    s.add_argument("--formulation", choices=FORMULATIONS, required=True)
    s.add_argument("--eval", nargs="+", required=True, help="ft_eval.py --out çıktıları (taban dahil)")
    s.add_argument("--train-report", nargs="+", required=True, help="train_report.json dosyaları")
    s.add_argument("--out", default=None)
    g = sub.add_parser("grid-args")
    g.add_argument("--freeze", required=True)
    g.add_argument("--task", type=int, required=True)
    c = sub.add_parser("check")
    c.add_argument("--freeze", required=True)
    c.add_argument("--rows", required=True)
    c.add_argument("--arm", required=True)
    c.add_argument("--look", type=int, required=True)
    c.add_argument("--config", required=True, help="dev koşusunun yapılandırması (RUN/config.json)")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        doc = freeze(Path(a.out))
        print(json.dumps({k: doc[k] for k in ("gate", "dev_looks", "grid")}, indent=1, ensure_ascii=False))
        return 0
    if a.cmd == "grid-args":
        print(" ".join(grid_args(json.loads(Path(a.freeze).read_text(encoding="utf-8")), a.task)))
        return 0
    if a.cmd == "make-config":
        cfg = make_config(Path(a.weights))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(cfg, indent=4, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(cfg, ensure_ascii=False))
        return 0
    if a.cmd == "select":
        doc = json.loads(Path(a.freeze).read_text(encoding="utf-8"))
        changed = frozen_changes(doc)
        if changed:
            raise SystemExit(f"E_FREEZE: dondurulmuş dosyalar değişti: {changed}")
        evals, eval_docs = {}, []
        for p in a.eval:
            e = json.loads(Path(p).read_text(encoding="utf-8"))
            eval_docs.append(e)
            evals.update(e["results"])
        reports = {}
        for p in a.train_report:
            rep = json.loads(Path(p).read_text(encoding="utf-8"))
            reports[rep["weights"]["dir"]] = rep
        err = protocol_errors(doc, eval_docs, reports, a.formulation)
        if err:
            raise SystemExit(f"E_PROTOCOL: {err}")
        res = select(evals, reports, a.formulation)
        print(json.dumps(res, indent=1, ensure_ascii=False))
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    res = check(Path(a.freeze), Path(a.rows), a.arm, a.look, Path(a.config))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["passes"] else 3


if __name__ == "__main__":
    sys.exit(main())
