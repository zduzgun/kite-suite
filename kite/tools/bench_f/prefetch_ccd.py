"""Network-only metadata prefetch for the 255 frozen public artifact CCD ids."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bench_f import select as S


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True, type=Path)
    study = parser.parse_args().study.resolve()
    S.verify_protocol(study, "meta")
    path = study / "sources_v2/artifacts_badlist.csv"
    if S.sha(path) != S.BADLIST_SHA:
        raise RuntimeError("Artifact source changed")
    codes = sorted({s.strip() for s in path.read_text().splitlines() if s.strip() and not s.startswith("#")})
    def fetch(code):
        obj = S.api_json(study, f"ccd_{code}", f"https://data.rcsb.org/rest/v1/core/chemcomp/{code}", missing_ok=True)
        return obj.get("http_status") != 404
    with ThreadPoolExecutor(max_workers=4) as pool:
        available = sum(pool.map(fetch, codes))
    summary = dict(utc=S.utc(), in_count=len(codes), out_count=available, unavailable=len(codes) - available,
                   operation="CCD metadata only; no candidate filtering or molecular calculations")
    S.write_json(study / "summary_ccd_meta.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
