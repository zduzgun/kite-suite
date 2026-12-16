"""Plan 4 Görev 4: eğitim komplekslerinin çapraz doğrulama grupları (prep_venv).

Yöntem kite-judge 2.0.0 `tools/kite_judge_data.py`'deki KITE-Judge gruplarıyla aynı (KITE1, 6214 havuz 1129 grup):
bütün zincirler MMseqs2 `easy-cluster --min-seq-id 0.30 -c 0.5 --cov-mode 0` ile kümelenir (`mmseqs_cluster`); bir
zinciri aynı kümede olan kompleksler aynı gruptadır (birleşik bileşen, `complex_groups`). Zincir dizileri Görev 1'in
`candidates.fasta` dosyasından alınır (aynı `chain_sequences` işleviyle üretildi; başlık `pdbbind_<id>_<zincir>`),
yalnız hazırlığı ok olan kimlikler.

  train_groups.py --records artifacts/<damga>_train_prep/records.jsonl --fasta WORK/candidates.fasta \
      --out artifacts/<damga>_train_groups --work ~/kite2_wsl/work/<damga>_train_groups
Çıktı: groups.tsv (id, group), summary.json.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

ENVROOT = Path(os.environ.get("ENVROOT", Path.home() / "kite2_wsl"))
CODE = ENVROOT / "package/kite_judge_2.0.0"
for p in (CODE / "src", CODE / "tools"):
    sys.path.insert(0, str(p))

import kite_judge_data as J  # noqa: E402

J.MMSEQS = ENVROOT / "bin/mmseqs-18-8cc5c/bin/mmseqs"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_fasta(path) -> list[tuple[str, str]]:
    items, name, seq = [], None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(seq)))
            name, seq = line[1:].strip(), []
        elif line.strip():
            seq.append(line.strip())
    if name is not None:
        items.append((name, "".join(seq)))
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=True)

    ok = sorted(r["id"] for r in map(json.loads, Path(a.records).read_text(encoding="utf-8").splitlines())
                if r["status"] == "ok")
    keep = set(ok)
    chains = []
    for name, seq in read_fasta(a.fasta):
        prefix, ident, chain = name.split("_", 2)
        if prefix != "pdbbind":
            raise ValueError(f"beklenmeyen başlık: {name}")
        if ident in keep:
            chains.append((f"{ident}_{chain}", seq))
    missing = keep - {n.split("_", 1)[0] for n, _ in chains}
    if missing:
        raise ValueError(f"zinciri olmayan kimlik: {sorted(missing)[:10]} ({len(missing)})")
    J.write_fasta(chains, work / "train_chains.fa")
    clu = J.mmseqs_cluster(work / "train_chains.fa", work / "cluster", threads=a.threads)
    groups = J.complex_groups(clu)
    with (out / "groups.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("id\tgroup\n")
        for i in ok:
            f.write(f"{i}\t{groups[i]}\n")
    sizes = Counter(groups[i] for i in ok)
    top = sizes.most_common(5)
    summary = dict(n_complexes=len(ok), n_chains=len(chains), n_chain_clusters=len(set(clu.values())),
                   n_groups=len(sizes), largest_groups=top, largest_frac=round(top[0][1] / len(ok), 4),
                   singleton_groups=sum(1 for v in sizes.values() if v == 1),
                   min_seq_id=J.SEQ_ID, coverage=J.COV, cov_mode=0,
                   fasta=str(a.fasta), fasta_sha256=sha256(a.fasta), records_sha256=sha256(a.records),
                   mmseqs=J.MMSEQS.as_posix(), mmseqs_sha256=sha256(J.MMSEQS),
                   kite_judge_data_sha256=sha256(J.__file__), script_sha256=sha256(__file__))
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n_complexes", "n_groups", "largest_groups", "largest_frac")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
