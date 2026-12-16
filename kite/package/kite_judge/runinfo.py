"""<out>/run.json: paket sürümü, komut, süreler, ortam sürümleri (kilitle karşılaştırma), varlık manifesti, girdi SHA256'ları."""
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, manifest

LOCKS = Path(__file__).resolve().parents[1] / "envs"
_FREEZE = ("import importlib.metadata as md\n"
           "print('\\n'.join(sorted({f\"{d.metadata['Name'].lower().replace('_', '-')}=={d.version}\" for d in md.distributions()})))")


def _norm(line):
    name, _, ver = line.partition("==")
    return f"{name.strip().lower().replace('_', '-')}=={ver.strip()}"


def env_freeze(python):
    out = subprocess.run([str(python), "-c", _FREEZE], capture_output=True, text=True, timeout=120)
    return out.stdout.split() if out.returncode == 0 else None


def env_report(python, lock):
    lock_lines = {_norm(l) for l in Path(lock).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
    fr = env_freeze(python)
    if fr is None:
        return dict(python=str(python), error="dondurma alınamadı", lock_satisfied=False)
    have = set(fr)
    return dict(python=str(python), freeze_sha256=hashlib.sha256("\n".join(fr).encode()).hexdigest(),
                lock_satisfied=lock_lines <= have, missing=sorted(lock_lines - have), n_extra=len(have - lock_lines))


def _utc(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def write_run_json(out, *, command, argv, rt, inputs, seed, exit_code, errors, extra=None, started=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    t0 = t1 if started is None else started
    doc = dict(package_version=__version__, command=command, argv=list(map(str, argv)), started_utc=_utc(t0), finished_utc=_utc(t1),
               wall_s=round(t1 - t0, 1),
               envs=dict(kite=env_report(rt.kite_python, LOCKS / "kite.lock"), prep=env_report(rt.prep_python, LOCKS / "prep.lock")),
               assets_manifest_sha256=manifest.sha256_file(rt.assets_dir / "MANIFEST.json"),
               inputs={k: dict(path=str(p), sha256=manifest.sha256_file(p) if Path(p).is_file() else None) for k, p in inputs.items()},
               seed=seed, exit_code=int(exit_code), errors=list(errors), **(extra or {}))
    (out / "run.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc
