#!/usr/bin/env python3
"""F_Bench command line tool.

Standard library only (Python 3.8+). RDKit is needed for `rebuild` only.

  verify              check SHA256SUMS, archive members and internal consistency
  summary             print the counts that the README quotes
  ids                 list case ids (filters: stratum, DEV300, status)
  show ID             print one case
  extract-inputs      write known-pocket docking inputs (no crystal ligand)
  extract-references  write evaluation references (crystal ligands)
  pocket-stats        measure how close box and start conformer are to the crystal ligand
  rebuild             repeat the final 1515-case selection from the 5371
                      geometry candidates with RDKit

Inputs and references are written to separate, empty directories. Never give
the reference directory to a docking engine.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = dict(
    search=22318, filter_entries=7760, geometry=5371, selected=1515,
    g1_excluded=3, main_evaluation=1512, ready=1396, not_prepared=116,
    clusters=977, dev300=300, input_files=1396 * 7,
    strata={"new_target": 641, "known_target_new_ligand": 592, "similar": 282},
)
WINDOW = ("2023-06-01", "2026-09-30")
FIRST_OBSERVED = "2023-06-07"
INPUT_NAMES = ("box.json", "ga.sdf", "gnina.sdf", "query.pdbqt", "query.sdf",
               "receptor.pdb", "receptor.pdbqt")
MEMBER = re.compile(r"^fixtures/([0-9a-z]{4})/(" + "|".join(re.escape(n) for n in INPUT_NAMES) + r")$")
REF_MEMBER = re.compile(r"^([0-9A-Z]{4})\.sdf$")
MARKERS = {"inputs": "FBENCH_INPUTS.json", "references": "FBENCH_REFERENCES.json"}


class Fail(Exception):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def version(root):
    path = Path(root) / "VERSION"
    return path.read_text(encoding="ascii").strip() if path.is_file() else "unknown"


def read_json(path):
    with open(path, "rb") as stream:
        return json.loads(stream.read())


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_cases(root):
    return read_tsv(Path(root) / "data" / "cases.tsv")


def read_jsonl(path):
    with open(path, "rb") as stream:
        return [json.loads(line) for line in stream.read().splitlines() if line.strip()]


# ---------------------------------------------------------------- checksums

SUM_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def parse_sums(root):
    """Return {relative posix path: sha256}. Accepts LF and CRLF line ends."""
    path = Path(root) / "SHA256SUMS"
    if not path.is_file():
        raise Fail("SHA256SUMS is missing")
    table = {}
    for number, line in enumerate(path.read_bytes().decode("ascii").splitlines(), 1):
        if not line.strip():
            continue
        match = SUM_LINE.match(line)
        if not match:
            raise Fail(f"SHA256SUMS line {number} is malformed")
        name = match.group(2)
        parts = name.split("/")
        if name.startswith("/") or "\\" in name or ".." in parts or "" in parts or ":" in parts[0]:
            raise Fail(f"SHA256SUMS line {number}: unsafe path {name!r}")
        if name in table:
            raise Fail(f"SHA256SUMS lists {name} twice")
        table[name] = match.group(1)
    return table


def check_checksums(root):
    """Compare SHA256SUMS with data/ and provenance/. Returns (errors, file_count)."""
    root = Path(root)
    errors = []
    try:
        table = parse_sums(root)
    except Fail as error:
        return [str(error)], 0
    for name, expected in sorted(table.items()):
        target = root / name
        if not target.is_file():
            errors.append(f"missing: {name}")
        elif sha256_file(target) != expected:
            errors.append(f"hash mismatch: {name}")
    present = set()
    for folder in ("data", "provenance"):
        base = root / folder
        if base.is_dir():
            present |= {p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file()}
    for name in sorted(present - set(table)):
        errors.append(f"not listed in SHA256SUMS: {name}")
    for name in sorted(table):
        if name.split("/")[0] not in ("data", "provenance"):
            errors.append(f"SHA256SUMS lists a file outside data/ and provenance/: {name}")
    return errors, len(table)


# --------------------------------------------------------------- archives

def input_index(root):
    return read_json(Path(root) / "data" / "input-index.json")


def iter_tar_files(path, mode):
    """Yield (name, bytes) for regular files only; any other member type is an error."""
    with tarfile.open(path, mode) as archive:
        for member in archive:
            if not member.isfile():
                raise Fail(f"{Path(path).name}: member {member.name!r} is not a regular file")
            yield member.name, archive.extractfile(member).read()


def check_archives(root):
    """Hash every member of every shard and of the reference archive."""
    root = Path(root)
    errors, files = [], 0
    index = input_index(root)
    seen = set()
    shard_names = sorted((root / "data" / "known-pocket").glob("shard-*.tar.gz"))
    used = {entry["archive"] for entry in index.values()}
    if {p.name for p in shard_names} != used:
        errors.append("shard files and input-index.json disagree")
    for shard in shard_names:
        try:
            for name, raw in iter_tar_files(shard, "r:gz"):
                match = MEMBER.match(name)
                if not match:
                    errors.append(f"{shard.name}: unexpected member {name}")
                    continue
                case, base = match.group(1).upper(), match.group(2)
                entry = index.get(case)
                if entry is None or entry["archive"] != shard.name:
                    errors.append(f"{shard.name}: {name} is not indexed for this shard")
                elif entry["files"].get(base) != sha256_bytes(raw):
                    errors.append(f"{shard.name}: hash mismatch {name}")
                elif (case, base) in seen:
                    errors.append(f"{shard.name}: duplicate member {name}")
                else:
                    seen.add((case, base))
                    files += 1
        except (Fail, tarfile.TarError, OSError) as error:
            errors.append(f"{shard.name}: {error}")
    wanted = {(case, base) for case, entry in index.items() for base in entry["files"]}
    for case, base in sorted(wanted - seen):
        errors.append(f"input file absent from shards: {case}/{base}")
    cases = {row["pdb_id"]: row for row in read_cases(root)}
    refs = 0
    try:
        got = set()
        for name, raw in iter_tar_files(root / "data" / "evaluation-references.tar", "r:"):
            match = REF_MEMBER.match(name)
            row = cases.get(match.group(1)) if match else None
            if row is None or row["evaluation"] != "1":
                errors.append(f"evaluation-references.tar: unexpected member {name}")
            elif sha256_bytes(raw) != row["reference_sha256"]:
                errors.append(f"evaluation-references.tar: hash mismatch {name}")
            elif name in got:
                errors.append(f"evaluation-references.tar: duplicate member {name}")
            else:
                got.add(name)
                refs += 1
        for pdb_id, row in cases.items():
            if row["evaluation"] == "1" and pdb_id + ".sdf" not in got:
                errors.append(f"reference absent: {pdb_id}")
    except (Fail, tarfile.TarError, OSError) as error:
        errors.append(f"evaluation-references.tar: {error}")
    return errors, files, refs


# ------------------------------------------------------------ consistency

def classify(identity, tanimoto):
    if identity < 0.30:
        return "new_target"
    return "known_target_new_ligand" if tanimoto < 0.70 else "similar"


def check_consistency(root):
    root = Path(root)
    errors = []

    def expect(condition, message):
        if not condition:
            errors.append(message)

    cases = read_cases(root)
    ids = [row["pdb_id"] for row in cases]
    selected = (root / "data" / "selected_ids.txt").read_text().split()
    expect(len(cases) == EXPECTED["selected"], f"cases.tsv has {len(cases)} rows")
    expect(ids == selected == sorted(set(ids)), "cases.tsv and selected_ids.txt differ or are not sorted and unique")
    expect(sum(r["evaluation"] == "1" for r in cases) == EXPECTED["main_evaluation"], "main evaluation count differs")
    g1 = [r for r in cases if r["known_pocket_status"] == "G1_GRAPH_MISMATCH"]
    expect(len(g1) == EXPECTED["g1_excluded"] and all(r["evaluation"] == "0" and not r["reference_sha256"] for r in g1),
           "G1 exclusions are inconsistent")
    ready = {r["pdb_id"] for r in cases if r["known_pocket_status"] == "ready"}
    expect(len(ready) == EXPECTED["ready"], "ready count differs")
    other = [r for r in cases if r["known_pocket_status"] not in ("ready", "G1_GRAPH_MISMATCH")]
    expect(len(other) == EXPECTED["not_prepared"], "not-prepared count differs")
    expect(ready == set(input_index(root)), "input-index.json does not cover exactly the ready cases")
    expect(all(len(v["files"]) == len(INPUT_NAMES) and set(v["files"]) == set(INPUT_NAMES)
               for v in input_index(root).values()), "an input-index entry lacks one of the seven files")
    dev = {r["pdb_id"] for r in cases if r["kite_mode_dev300"] == "1"}
    expect(len(dev) == EXPECTED["dev300"] and dev <= ready, "DEV300 flags are inconsistent")
    dates = [r["first_release"] for r in cases]
    expect(WINDOW[0] <= min(dates) and max(dates) <= WINDOW[1], "a release date lies outside the query window")
    expect(min(dates) == FIRST_OBSERVED, "first observed release date changed")
    expect(all(float(r["resolution_A"]) <= 2.5 and float(r["r_free"]) <= 0.30 and float(r["rscc"]) >= 0.90 for r in cases),
           "a structure quality threshold is violated")
    expect(dict(Counter(r["stratum"] for r in cases)) == EXPECTED["strata"], "stratum counts differ")
    prov = root / "provenance"
    expect(read_json(prov / "strata.json")["strata"] == EXPECTED["strata"], "provenance/strata.json differs")
    chain = [("search", "meta"), ("meta", "filter"), ("filter", "download"), ("download", "geom"),
             ("geom", "cluster"), ("cluster", "strata"), ("strata", "finalize")]
    for first, second in chain:
        expect(read_json(prov / f"{first}.json")["out_count"] == read_json(prov / f"{second}.json")["in_count"],
               f"stage counts do not chain: {first} -> {second}")
    expect(read_json(prov / "search.json")["out_count"] == EXPECTED["search"], "search count differs")
    expect(read_json(prov / "geom.json")["out_count"] == EXPECTED["geometry"], "geometry count differs")
    expect(read_json(prov / "finalize.json")["out_count"] == EXPECTED["selected"], "finalize count differs")
    manifest = read_jsonl(root / "data" / "manifest.jsonl")
    expect([m["pdb_id"] for m in manifest] == ids, "manifest.jsonl ids differ from cases.tsv")
    for m, row in zip(manifest, cases):
        record = m["filter_record"]
        if classify(record["max_identity"], record["max_Tanimoto"]) != m["stratum"] or m["stratum"] != row["stratum"]:
            errors.append(f"stratum rule fails for {row['pdb_id']}")
        if m["release_date"] != row["first_release"] or record["component_id"] != row["ligand"]:
            errors.append(f"manifest and cases.tsv differ for {row['pdb_id']}")
    candidates = read_tsv(prov / "cluster-candidates.tsv")
    expect(len(candidates) == EXPECTED["geometry"], "cluster-candidates.tsv row count differs")
    expect(len({r["cluster"] for r in candidates}) == EXPECTED["clusters"], "cluster count differs")
    by_id = {r["pdb_id"]: r["cluster"] for r in candidates}
    expect(all(by_id.get(r["pdb_id"]) == r["cluster"] for r in cases), "cluster ids differ from candidates")
    history = Counter(r["last_stage"] for r in read_tsv(prov / "entry-history.tsv"))
    expect(sum(history.values()) == EXPECTED["search"] and history["selected"] == EXPECTED["selected"],
           "entry-history.tsv counts differ")
    return errors


# ------------------------------------------------------------------ rebuild

def rebuild_selection(root):
    """Greedy cluster selection exactly as select.py stage_cluster (ECFP4, 2048 bits)."""
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    rows = read_tsv(Path(root) / "provenance" / "cluster-candidates.tsv")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    groups = defaultdict(list)
    for row in rows:
        groups[row["cluster"]].append(row)
    chosen, rejected = [], Counter()
    for group in sorted(groups):
        fps = []
        for row in sorted(groups[group], key=lambda r: (float(r["resolution_A"]), r["pdb_id"])):
            if len(fps) >= 3:
                rejected["cluster_cap"] += 1
                continue
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                raise Fail(f"RDKit cannot parse the SMILES of {row['pdb_id']}")
            fp = gen.GetFingerprint(Chem.RemoveHs(mol))
            if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= 0.70:
                rejected["cluster_ligand_similarity"] += 1
                continue
            chosen.append(row["pdb_id"])
            fps.append(fp)
    return sorted(chosen), dict(rejected), rdBase.rdkitVersion


# ------------------------------------------------------------- pocket stats

def molfile_heavy(raw):
    """Heavy atom coordinates of a V2000 molfile (first record)."""
    lines = raw.decode("ascii", "replace").splitlines()
    if len(lines) < 4 or "V2000" not in lines[3]:
        raise Fail("only V2000 molfiles are supported")
    count = int(lines[3][0:3])
    atoms = []
    for line in lines[4:4 + count]:
        if line[31:34].strip() not in ("H", "D", "T"):
            atoms.append((float(line[0:10]), float(line[10:20]), float(line[20:30])))
    return atoms


def centroid(atoms):
    return tuple(sum(a[i] for a in atoms) / len(atoms) for i in range(3))


def distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def pocket_stats(root):
    """How much crystal information the known-pocket inputs carry (box and start pose)."""
    root = Path(root)
    refs = {}
    for name, raw in iter_tar_files(root / "data" / "evaluation-references.tar", "r:"):
        refs[name[:-4]] = molfile_heavy(raw)
    index = input_index(root)
    box_gap, query_gap, inside_all, sizes = [], [], 0, []
    for shard in sorted({v["archive"] for v in index.values()}):
        found = defaultdict(dict)
        for name, raw in iter_tar_files(root / "data" / "known-pocket" / shard, "r:gz"):
            match = MEMBER.match(name)
            if match and match.group(2) in ("box.json", "query.sdf"):
                found[match.group(1).upper()][match.group(2)] = raw
        for case, files in sorted(found.items()):
            ligand = refs[case]
            box = json.loads(files["box.json"])
            center, size = box["center_A"], box["size_A"]
            box_gap.append(distance(center, centroid(ligand)))
            query_gap.append(distance(centroid(molfile_heavy(files["query.sdf"])), centroid(ligand)))
            inside_all += all(abs(a[i] - center[i]) <= size[i] / 2 + 1e-6 for a in ligand for i in range(3))
            sizes.extend(size)
    return dict(cases=len(box_gap), box_center_to_ligand_centroid_A=[min(box_gap), statistics.median(box_gap), max(box_gap)],
                box_edge_A=[min(sizes), statistics.median(sizes), max(sizes)],
                crystal_ligand_fully_inside_box=inside_all,
                start_conformer_centroid_to_ligand_centroid_A=[min(query_gap), statistics.median(query_gap), max(query_gap)])


# ------------------------------------------------------------ safe output

def inside(path, folder):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    return path == folder or folder in path.parents


def prepare_target(root, out, kind):
    """Return a resolved, empty-or-new target directory or raise Fail."""
    out = Path(out).resolve()
    for forbidden in ("data", "provenance", ".git", "tools", "tests"):
        if inside(out, Path(root) / forbidden):
            raise Fail(f"refusing to write inside {forbidden}/ of the repository")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Fail(f"{out} exists and is not an empty directory")
    for folder in [out] + list(out.parents):
        for name in MARKERS.values():
            if (folder / name).exists():
                raise Fail(f"{folder} already belongs to an F_Bench extraction ({name}); "
                           "use a separate directory that is not nested in it")
    return out


def finish(staging, out, kind, root, ids, listing):
    write_text(staging / "SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(listing.items())))
    marker = dict(kind=kind, fbench_version=version(root), count=len(ids), ids=sorted(ids))
    write_text(staging / MARKERS[kind], json.dumps(marker, indent=1) + "\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.rmdir()
    os.replace(staging, out)


def write_text(path, text):
    with open(path, "w", encoding="ascii", newline="\n") as stream:
        stream.write(text)


def write_checked(path, raw, expected):
    if sha256_bytes(raw) != expected:
        raise Fail(f"hash mismatch while extracting {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as stream:
        stream.write(raw)


def extract_inputs(root, ids, out):
    root = Path(root)
    out = prepare_target(root, out, "inputs")
    index = input_index(root)
    bad = [i for i in ids if i not in index]
    if bad:
        raise Fail("not extractable as known-pocket inputs: " + ", ".join(bad[:10]))
    staging = out.with_name(out.name + ".partial")
    if staging.exists():
        raise Fail(f"{staging} exists; remove it first")
    by_shard = defaultdict(set)
    for case in ids:
        by_shard[index[case]["archive"]].add(case)
    listing, done = {}, set()
    try:
        for shard, wanted in sorted(by_shard.items()):
            for name, raw in iter_tar_files(root / "data" / "known-pocket" / shard, "r:gz"):
                match = MEMBER.match(name)
                if not match:
                    raise Fail(f"{shard}: unexpected member {name}")
                case, base = match.group(1).upper(), match.group(2)
                if case in wanted:
                    write_checked(staging / case / base, raw, index[case]["files"][base])
                    listing[f"{case}/{base}"] = index[case]["files"][base]
                    done.add((case, base))
        if len(done) != len(ids) * len(INPUT_NAMES):
            raise Fail("some requested input files were not found in the shards")
        finish(staging, out, "inputs", root, ids, listing)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return out, len(done)


def extract_references(root, ids, out):
    root = Path(root)
    out = prepare_target(root, out, "references")
    cases = {r["pdb_id"]: r for r in read_cases(root)}
    bad = [i for i in ids if i not in cases or cases[i]["evaluation"] != "1"]
    if bad:
        raise Fail("no evaluation reference exists for: " + ", ".join(bad[:10]))
    staging = out.with_name(out.name + ".partial")
    if staging.exists():
        raise Fail(f"{staging} exists; remove it first")
    wanted, listing = set(ids), {}
    try:
        for name, raw in iter_tar_files(root / "data" / "evaluation-references.tar", "r:"):
            match = REF_MEMBER.match(name)
            if match and match.group(1) in wanted:
                write_checked(staging / name, raw, cases[match.group(1)]["reference_sha256"])
                listing[name] = cases[match.group(1)]["reference_sha256"]
        if len(listing) != len(wanted):
            raise Fail("some requested references were not found")
        finish(staging, out, "references", root, ids, listing)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return out, len(listing)


# ------------------------------------------------------------------ commands

def choose(args, cases, kind):
    pool = cases
    if kind == "inputs":
        pool = [r for r in cases if r["known_pocket_status"] == "ready"]
    elif kind == "references":
        pool = [r for r in cases if r["evaluation"] == "1"]
    if getattr(args, "stratum", None):
        pool = [r for r in pool if r["stratum"] == args.stratum]
    if getattr(args, "dev300", False):
        pool = [r for r in pool if r["kite_mode_dev300"] == "1"]
    if getattr(args, "non_dev300", False):
        pool = [r for r in pool if r["kite_mode_dev300"] == "0"]
    explicit = list(getattr(args, "ids", None) or [])
    if getattr(args, "ids_file", None):
        explicit += Path(args.ids_file).read_text().split()
    if explicit:
        known = {r["pdb_id"] for r in cases}
        explicit = [i.upper() for i in explicit]
        unknown = [i for i in explicit if i not in known]
        if unknown:
            raise Fail("unknown id: " + ", ".join(unknown[:10]))
        keep = {r["pdb_id"] for r in pool}
        if getattr(args, "strict_ids", False):
            missing = [i for i in explicit if i not in keep]
            if missing:
                raise Fail("not available for this command or filtered out: " + ", ".join(missing[:10]))
        return sorted(set(explicit))
    if not getattr(args, "all", False) and kind in ("inputs", "references"):
        raise Fail("give --ids, --ids-file or --all")
    return [r["pdb_id"] for r in pool]


def cmd_verify(args):
    root = Path(args.root)
    errors, count = check_checksums(root)
    print(f"checksums: {count} files listed in SHA256SUMS, {len(errors)} problem(s)")
    if errors:
        for line in errors[:50]:
            print("  " + line)
        return 1
    errors = check_consistency(root)
    print(f"consistency: {len(errors)} problem(s)")
    for line in errors[:50]:
        print("  " + line)
    if errors:
        return 1
    if not args.quick:
        errors, files, refs = check_archives(root)
        print(f"archives: {files} input files and {refs} references hashed, {len(errors)} problem(s)")
        for line in errors[:50]:
            print("  " + line)
        if errors:
            return 1
    print(f"F_Bench {version(root)}: OK")
    return 0


def cmd_summary(args):
    root = Path(args.root)
    cases = read_cases(root)
    count = Counter
    summary = dict(
        version=version(root), selected=len(cases),
        main_evaluation=sum(r["evaluation"] == "1" for r in cases),
        g1_excluded=sum(r["known_pocket_status"] == "G1_GRAPH_MISMATCH" for r in cases),
        known_pocket_ready=sum(r["known_pocket_status"] == "ready" for r in cases),
        not_prepared=dict(sorted(count(r["known_pocket_status"] for r in cases
                                       if r["known_pocket_status"] not in ("ready", "G1_GRAPH_MISMATCH")).items())),
        strata=dict(count(r["stratum"] for r in cases)),
        strata_ready=dict(count(r["stratum"] for r in cases if r["known_pocket_status"] == "ready")),
        release_years=dict(sorted(count(r["first_release"][:4] for r in cases).items())),
        release_range=[min(r["first_release"] for r in cases), max(r["first_release"] for r in cases)],
        clusters=len({r["cluster"] for r in cases}),
        cases_per_cluster=dict(sorted(count(count(r["cluster"] for r in cases).values()).items())),
        dev300=sum(r["kite_mode_dev300"] == "1" for r in cases),
        g2_stereo_difference_flagged=sum(r["g2_stereo_difference"] == "1" for r in cases),
    )
    if args.json:
        print(json.dumps(summary, indent=1))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0


def cmd_ids(args):
    cases = read_cases(args.root)
    rows = cases
    if args.status == "ready":
        rows = [r for r in rows if r["known_pocket_status"] == "ready"]
    elif args.status == "not-ready":
        rows = [r for r in rows if r["known_pocket_status"] != "ready"]
    elif args.status == "evaluation":
        rows = [r for r in rows if r["evaluation"] == "1"]
    keep = set(choose(args, rows, "any"))
    for row in rows:
        if row["pdb_id"] in keep:
            print(row["pdb_id"])
    return 0


def cmd_show(args):
    cases = {r["pdb_id"]: r for r in read_cases(args.root)}
    key = args.id.upper()
    if key not in cases:
        raise Fail(f"unknown id {args.id}")
    for name, value in cases[key].items():
        print(f"{name}: {value}")
    for record in read_jsonl(Path(args.root) / "data" / "manifest.jsonl"):
        if record["pdb_id"] == key:
            filt = record["filter_record"]
            for name in ("SMILES_stereo", "InChIKey", "formula", "formula_weight", "contacts",
                         "max_identity", "max_Tanimoto", "nearby_ion_count", "binding_affinity"):
                print(f"{name}: {filt[name]}")
            break
    entry = input_index(args.root).get(key)
    if entry:
        print("input shard: " + entry["archive"])
    return 0


def cmd_extract_inputs(args):
    cases = read_cases(args.root)
    args.strict_ids = True
    ids = choose(args, cases, "inputs")
    if not ids:
        raise Fail("no case selected")
    out, files = extract_inputs(args.root, ids, args.out)
    print(f"{len(ids)} cases, {files} files written to {out}")
    print("These are docking inputs. The crystal ligand is not among them. "
          "Keep evaluation references in a different directory.")
    return 0


def cmd_extract_references(args):
    cases = read_cases(args.root)
    args.strict_ids = True
    ids = choose(args, cases, "references")
    if not ids:
        raise Fail("no case selected")
    out, files = extract_references(args.root, ids, args.out)
    print(f"{len(ids)} references written to {out}")
    print("These are crystal ligand coordinates. Do not give them to a docking engine.")
    return 0


def cmd_rebuild(args):
    root = Path(args.root)
    try:
        chosen, rejected, rdkit_version = rebuild_selection(root)
    except ImportError:
        raise Fail("RDKit is required for `rebuild` (tested with 2025.09.4)")
    frozen = (root / "data" / "selected_ids.txt").read_text().split()
    prov = read_json(root / "provenance" / "cluster.json")
    pinned = read_json(root / "provenance" / "protocol.json")["versions"]["rdkit"]
    same = chosen == frozen
    counts_ok = rejected == prov["rejected_by_reason"]
    print(f"RDKit {rdkit_version} (frozen run used {pinned})")
    print(f"candidates: {EXPECTED['geometry']}, selected: {len(chosen)}, rejected: {rejected}")
    print(f"identical to data/selected_ids.txt: {same}; rejection counts equal provenance/cluster.json: {counts_ok}")
    if not same:
        print("only in rebuild: " + " ".join(sorted(set(chosen) - set(frozen))[:20]))
        print("only in frozen:  " + " ".join(sorted(set(frozen) - set(chosen))[:20]))
    if args.out:
        out = prepare_target(root, args.out, "rebuild")
        out.mkdir(parents=True)
        write_text(out / "selected_ids.rebuilt.txt", "".join(f"{i}\n" for i in chosen))
        report = dict(rdkit=rdkit_version, frozen_rdkit=pinned, selected=len(chosen), rejected=rejected,
                      identical_to_frozen=same, rejection_counts_equal=counts_ok)
        write_text(out / "rebuild-report.json", json.dumps(report, indent=1) + "\n")
        print(f"report written to {out}")
    return 0 if same and counts_ok else 1


def cmd_pocket_stats(args):
    stats = pocket_stats(args.root)
    labels = ("min", "median", "max")
    for key, value in stats.items():
        if isinstance(value, list):
            value = ", ".join(f"{l} {v:.2f}" for l, v in zip(labels, value))
        print(f"{key}: {value}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="fbench.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(ROOT), help="repository root (default: this clone)")
    sub = parser.add_subparsers(dest="command", required=True)

    def selectors(p):
        p.add_argument("--ids", nargs="+", metavar="ID", help="PDB ids, for example 10GW")
        p.add_argument("--ids-file", help="text file with one id per line")
        p.add_argument("--all", action="store_true", help="every eligible case")
        p.add_argument("--stratum", choices=sorted(EXPECTED["strata"]))
        p.add_argument("--dev300", action="store_true", help="only the 300 torsion-stratified KITE comparison cases")
        p.add_argument("--non-dev300", action="store_true", help="only the other cases")

    p = sub.add_parser("verify", help="check checksums, archives and consistency")
    p.add_argument("--quick", action="store_true", help="skip hashing archive members")
    p.set_defaults(run=cmd_verify)
    p = sub.add_parser("summary", help="print headline counts")
    p.add_argument("--json", action="store_true")
    p.set_defaults(run=cmd_summary)
    p = sub.add_parser("ids", help="list case ids")
    selectors(p)
    p.add_argument("--status", choices=("any", "ready", "not-ready", "evaluation"), default="any")
    p.set_defaults(run=cmd_ids)
    p = sub.add_parser("show", help="print one case")
    p.add_argument("id")
    p.set_defaults(run=cmd_show)
    p = sub.add_parser("extract-inputs", help="write known-pocket docking inputs")
    selectors(p)
    p.add_argument("--out", required=True, help="new or empty directory")
    p.set_defaults(run=cmd_extract_inputs)
    p = sub.add_parser("extract-references", help="write evaluation references")
    selectors(p)
    p.add_argument("--out", required=True, help="new or empty directory, separate from the inputs")
    p.set_defaults(run=cmd_extract_references)
    p = sub.add_parser("pocket-stats", help="measure box and start-conformer positions against the references")
    p.set_defaults(run=cmd_pocket_stats)
    p = sub.add_parser("rebuild", help="repeat the 1515-case selection (needs RDKit)")
    p.add_argument("--out", help="optional new directory for the rebuilt id list and report")
    p.set_defaults(run=cmd_rebuild)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except Fail as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
