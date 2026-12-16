#!/usr/bin/env python3
"""Prepare the external KITE MMFF94 data file from a local, pinned RDKit Params.cpp."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

SOURCE_SHA256 = "91af3ffd45515712bb787d2c14c4a1c890367fc15e1a71b1d1782a60a0e34b7f"
PROPERTIES = ("atno", "crd", "val", "pilp", "mltb", "arom", "linh", "sbmb")


def string_rows(source, name):
    literal = r'"(?:[^"\\]|\\.)*"'
    match = re.search(rf"const std::string {name} =\s*((?:{literal}\s*)+);", source)
    if match is None:
        raise ValueError(f"Cannot find {name} in the expected source")
    decoded = "".join(json.loads(text, strict=False) for text in re.findall(literal, match[1]))
    return [
        line.split()
        for line in decoded.splitlines()
        if line.strip() and not line.lstrip().startswith("*")
    ]


def torsion_row(fields):
    torsion_type, first, left, right, last = map(int, fields[:5])
    if left > right or (left == right and first > last):
        left, right, first, last = right, left, last, first
    coefficients = [struct.unpack("<Q", struct.pack("<d", float(x)))[0] for x in fields[5:8]]
    return [left, right, first, last, torsion_type], coefficients


def make_payload(raw):
    actual = hashlib.sha256(raw).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"Params.cpp SHA-256 mismatch. Expected {SOURCE_SHA256}, got {actual}.")
    source = raw.decode("utf-8")
    match = re.search(r"defaultMMFFArom = \{([^}]+)\}", source)
    if match is None:
        raise ValueError("Cannot find defaultMMFFArom in the expected source")
    aromatic = [int(value) for value in match[1].split(",") if value.strip()]
    definitions = [None] * 100
    for fields in string_rows(source, "defaultMMFFDef"):
        atom_type = int(fields[1])
        if definitions[atom_type] is None:
            definitions[atom_type] = list(map(int, fields[2:6]))
    properties = [None] * 100
    for fields in string_rows(source, "defaultMMFFProp"):
        properties[int(fields[0])] = dict(zip(PROPERTIES, map(int, fields[1:9])))
    torsions = sorted(torsion_row(fields) for fields in string_rows(source, "defaultMMFFTor"))
    if len(aromatic) != 17 or len(torsions) != 926:
        raise ValueError("Unexpected MMFF94 table size")
    tables = dict(aromatic=aromatic, definitions=definitions, properties=properties, torsions=torsions)
    return (json.dumps(tables, separators=(",", ":")) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="local copy of the pinned RDKit Params.cpp")
    parser.add_argument("output", type=Path, help="path for the user's MMFF94 data file")
    args = parser.parse_args()
    try:
        payload = make_payload(args.source.read_bytes())
        with args.output.open("xb") as handle:
            handle.write(payload)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{hashlib.sha256(payload).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
