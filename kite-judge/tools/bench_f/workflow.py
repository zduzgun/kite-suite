"""Coordinate B2 completion, technical tests and the frozen F0 stages locally."""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from bench_f import select as S


def ready(root):
    runner = root / "artifacts/20261009T072219Z_runner"
    return (all((runner / "done" / filename).is_file() for filename in
                ("114_b2_run_rust.rc", "115_b2_analyze.rc"))
            and not list((runner / "queue").glob("*.sh")))


def status(study, phase, **details):
    S.write_json(study / "workflow_status.json", dict(utc=S.utc(), phase=phase, **details))
    print(json.dumps(dict(utc=S.utc(), phase=phase, **details)), flush=True)


def command(study, name, args):
    attempt = 1
    while (study / f"{name}_{attempt:02d}.log").exists():
        attempt += 1
    log = study / f"{name}_{attempt:02d}.log"
    started = S.utc()
    with log.open("w") as handle:
        completed = subprocess.run(args, cwd=S.ROOT, stdout=handle, stderr=subprocess.STDOUT)
    record = dict(command=args, exit_code=completed.returncode, started_utc=started, finished_utc=S.utc(),
                  log=log.name, log_sha256=S.sha(log), selector_sha256=S.sha(S.__file__))
    S.write_json(study / f"{name}_{attempt:02d}.receipt.json", record)
    if completed.returncode:
        status(study, "FAILED", command=name, exit_code=completed.returncode, log=log.name)
        raise RuntimeError(f"{name} failed with {completed.returncode}; {log}")
    return record, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    study = args.study.resolve()
    if study.parent != S.ROOT / "artifacts" or study.name != "20261010T093951Z_bench_f_select":
        raise RuntimeError("Unexpected study path")
    while not ready(S.ROOT):
        status(study, "WAITING_B2_MARKERS_AND_EMPTY_QUEUE")
        time.sleep(30)
    b2 = {name: (S.ROOT / "artifacts/20261009T072219Z_runner/done" / name).read_text().strip()
          for name in ("114_b2_run_rust.rc", "115_b2_analyze.rc")}
    S.write_json(study / "b2_completion_receipt.json", dict(utc=S.utc(), markers=b2, queue_empty=True))
    receipt_path = study / "full_tests_verified.json"
    if not receipt_path.exists():
        status(study, "TECHNICAL_TESTS")
        record, log = command(study, "full_tests", [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/"])
        text = log.read_text()
        record.update({key: int(match.group(1)) if (match := re.search(rf"(\d+) {key}", text)) else 0
                       for key in ("passed", "failed", "skipped")})
        if not record["passed"] or record["failed"]:
            raise RuntimeError("Full test outcome cannot be verified")
        record["b2_receipt_sha256"] = S.sha(study / "b2_completion_receipt.json")
        S.write_json(receipt_path, record)
    while not (study / "summary_meta.json").exists():
        status(study, "WAITING_METADATA_COMPLETION")
        time.sleep(30)
    for stage in ("filter", "download", "geom", "cluster", "strata", "finalize"):
        status(study, stage.upper())
        existing = study / f"summary_{stage}.json"
        if existing.exists():
            prior = S.read_json(existing)
            if stage != "finalize" and S.sha(study / f"{stage}.jsonl") != prior["output_sha256"]:
                raise RuntimeError("Completed stage digest changed")
            continue
        command(study, stage, [sys.executable, "tools/bench_f/select.py", stage, "--study", str(study)])
    summary = S.read_json(study / "summary.json")
    status(study, "COMPLETE", F0=summary["F0"], selected=summary["n_selected"], strata=summary["strata"])


if __name__ == "__main__":
    main()
