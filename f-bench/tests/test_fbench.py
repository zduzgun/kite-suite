"""Tests for tools/fbench.py. Standard library only; the rebuild test needs RDKit.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import fbench  # noqa: E402

try:
    import rdkit  # noqa: F401
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def add(archive, name, raw, kind=tarfile.REGTYPE, link=""):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = link
    info.size = len(raw) if kind == tarfile.REGTYPE else 0
    archive.addfile(info, io.BytesIO(raw) if kind == tarfile.REGTYPE else None)


class SyntheticRoot(unittest.TestCase):
    """A tiny repository: one data file, one provenance file, SHA256SUMS."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "data").mkdir()
        (self.root / "provenance").mkdir()
        (self.root / "data" / "a.txt").write_bytes(b"alpha\n")
        (self.root / "provenance" / "b.txt").write_bytes(b"beta\n")
        self.sums()

    def tearDown(self):
        self.tmp.cleanup()

    def sums(self, extra=""):
        lines = "".join(f"{digest((self.root / n).read_bytes())}  {n}\n" for n in ("data/a.txt", "provenance/b.txt"))
        (self.root / "SHA256SUMS").write_bytes((lines + extra).encode())

    def test_clean_root_passes(self):
        self.assertEqual(fbench.check_checksums(self.root), ([], 2))

    def test_crlf_sums_file_is_accepted(self):
        raw = (self.root / "SHA256SUMS").read_bytes().replace(b"\n", b"\r\n")
        (self.root / "SHA256SUMS").write_bytes(raw)
        self.assertEqual(fbench.check_checksums(self.root)[0], [])

    def test_modified_file_is_reported(self):
        (self.root / "data" / "a.txt").write_bytes(b"alpha!\n")
        errors, _ = fbench.check_checksums(self.root)
        self.assertEqual(errors, ["hash mismatch: data/a.txt"])

    def test_missing_file_is_reported(self):
        (self.root / "data" / "a.txt").unlink()
        self.assertEqual(fbench.check_checksums(self.root)[0], ["missing: data/a.txt"])

    def test_unlisted_file_is_reported(self):
        (self.root / "data" / "extra.txt").write_bytes(b"x")
        self.assertEqual(fbench.check_checksums(self.root)[0], ["not listed in SHA256SUMS: data/extra.txt"])

    def test_unsafe_paths_are_rejected(self):
        for bad in ("../outside", "/abs/path", "data//x", "C:/x", "data\\x"):
            self.sums(f"{'0' * 64}  {bad}\n")
            errors, _ = fbench.check_checksums(self.root)
            self.assertTrue(errors and "unsafe path" in errors[0], bad)

    def test_duplicate_and_malformed_lines(self):
        first = digest(b"alpha\n")
        self.sums(f"{first}  data/a.txt\n")
        self.assertIn("twice", fbench.check_checksums(self.root)[0][0])
        self.sums("not a checksum line\n")
        self.assertIn("malformed", fbench.check_checksums(self.root)[0][0])


class ArchiveSafety(unittest.TestCase):
    def test_links_and_directories_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind, link in ((tarfile.SYMTYPE, "/etc/passwd"), (tarfile.LNKTYPE, "x"), (tarfile.DIRTYPE, "")):
                path = Path(tmp) / f"{kind.decode()}.tar"
                with tarfile.open(path, "w") as archive:
                    add(archive, "fixtures/10gw/box.json", b"", kind, link)
                with self.assertRaises(fbench.Fail):
                    list(fbench.iter_tar_files(path, "r:"))

    def test_member_pattern_rejects_traversal(self):
        for bad in ("../fixtures/10gw/box.json", "fixtures/10gw/../../x", "fixtures/10gw/evil.sh",
                    "/fixtures/10gw/box.json", "fixtures/10gw/sub/box.json", "10GW.sdf/../x"):
            self.assertIsNone(fbench.MEMBER.match(bad), bad)
            self.assertIsNone(fbench.REF_MEMBER.match(bad), bad)
        self.assertTrue(fbench.MEMBER.match("fixtures/10gw/receptor.pdb"))
        self.assertTrue(fbench.REF_MEMBER.match("10GW.sdf"))


class TargetGuards(unittest.TestCase):
    def test_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for folder in ("data", "provenance", "tools"):
                with self.assertRaises(fbench.Fail):
                    fbench.prepare_target(ROOT, ROOT / folder / "x", "inputs")
            busy = tmp / "busy"
            busy.mkdir()
            (busy / "file").write_bytes(b"1")
            with self.assertRaises(fbench.Fail):
                fbench.prepare_target(ROOT, busy, "inputs")
            owned = tmp / "owned"
            owned.mkdir()
            (owned / fbench.MARKERS["inputs"]).write_bytes(b"{}")
            with self.assertRaises(fbench.Fail):
                fbench.prepare_target(ROOT, owned / "nested", "references")
            self.assertEqual(fbench.prepare_target(ROOT, tmp / "fresh", "inputs"), (tmp / "fresh").resolve())


class RealRepository(unittest.TestCase):
    """Runs against the checked-out data; needs the full clone."""

    @classmethod
    def setUpClass(cls):
        cls.cases = fbench.read_cases(ROOT)

    def test_verify_all(self):
        self.assertEqual(fbench.check_checksums(ROOT)[0], [])
        self.assertEqual(fbench.check_consistency(ROOT), [])
        errors, files, refs = fbench.check_archives(ROOT)
        self.assertEqual((errors, files, refs), ([], 9772, 1512))

    def test_headline_counts(self):
        statuses = [r["known_pocket_status"] for r in self.cases]
        self.assertEqual(len(self.cases), 1515)
        self.assertEqual(statuses.count("ready"), 1396)
        self.assertEqual(statuses.count("G1_GRAPH_MISMATCH"), 3)
        self.assertEqual(sum(r["evaluation"] == "1" for r in self.cases), 1512)
        self.assertEqual(sum(s not in ("ready", "G1_GRAPH_MISMATCH") for s in statuses), 116)
        self.assertEqual(min(r["first_release"] for r in self.cases), "2023-06-07")
        self.assertEqual({r["pdb_id"] for r in self.cases if r["known_pocket_status"] == "G1_GRAPH_MISMATCH"},
                         {"8YX5", "9AWX", "9BKQ"})

    def test_extract_10gw_in_separate_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            inputs, refs = tmp / "inputs", tmp / "refs"
            self.assertEqual(fbench.main(["extract-inputs", "--ids", "10GW", "--out", str(inputs)]), 0)
            self.assertEqual(fbench.main(["extract-references", "--ids", "10GW", "--out", str(refs)]), 0)
            names = sorted(p.name for p in (inputs / "10GW").iterdir())
            self.assertEqual(names, sorted(fbench.INPUT_NAMES))
            self.assertEqual(sorted(p.name for p in refs.iterdir() if p.suffix == ".sdf"), ["10GW.sdf"])
            ref_hash = digest((refs / "10GW.sdf").read_bytes())
            self.assertEqual(ref_hash, next(r for r in self.cases if r["pdb_id"] == "10GW")["reference_sha256"])
            # the crystal ligand must not be hiding among the inputs
            self.assertNotIn(ref_hash, [digest(p.read_bytes()) for p in (inputs / "10GW").iterdir()])
            for folder in (inputs, refs):
                lines = (folder / "SHA256SUMS").read_text().splitlines()
                for line in lines:
                    value, name = line.split("  ", 1)
                    self.assertEqual(digest((folder / name).read_bytes()), value)
            # the two directories cannot be mixed
            self.assertEqual(fbench.main(["extract-references", "--ids", "10HA", "--out", str(inputs / "refs")]), 2)
            self.assertEqual(fbench.main(["extract-inputs", "--ids", "10HA", "--out", str(inputs)]), 2)
            self.assertFalse(list(tmp.glob("*.partial")))

    def test_extraction_refuses_unprepared_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            not_ready = next(r["pdb_id"] for r in self.cases if r["known_pocket_status"] == "E_STEREO")
            g1 = "8YX5"
            self.assertEqual(fbench.main(["extract-inputs", "--ids", not_ready, "--out", str(Path(tmp) / "a")]), 2)
            self.assertEqual(fbench.main(["extract-inputs", "--ids", "ZZZZ", "--out", str(Path(tmp) / "b")]), 2)
            self.assertEqual(fbench.main(["extract-references", "--ids", g1, "--out", str(Path(tmp) / "c")]), 2)
            self.assertEqual(os.listdir(tmp), [])

    def test_pocket_stats_match_readme(self):
        stats = fbench.pocket_stats(ROOT)
        self.assertEqual(stats["cases"], 1396)
        self.assertEqual(stats["crystal_ligand_fully_inside_box"], 1396)
        low, median, high = stats["box_center_to_ligand_centroid_A"]
        self.assertEqual((round(low, 2), round(median, 2), round(high, 2)), (0.05, 0.81, 2.79))
        low, median, high = stats["start_conformer_centroid_to_ligand_centroid_A"]
        self.assertEqual(round(low, 2), 3.91)
        self.assertAlmostEqual(median, 36.35, delta=0.01)

    def test_ids_filters(self):
        ids = fbench.choose(type("A", (), dict(stratum="new_target", dev300=False, non_dev300=False,
                                               ids=None, ids_file=None, all=True))(), self.cases, "inputs")
        self.assertEqual(len(ids), 595)

    @unittest.skipUnless(HAVE_RDKIT, "RDKit is not installed")
    def test_rebuild_reproduces_selection(self):
        chosen, rejected, _ = fbench.rebuild_selection(ROOT)
        self.assertEqual(chosen, (ROOT / "data" / "selected_ids.txt").read_text().split())
        self.assertEqual(rejected, {"cluster_cap": 2852, "cluster_ligand_similarity": 1004})


class Attributes(unittest.TestCase):
    def test_gitattributes_protect_frozen_bytes(self):
        lines = (ROOT / ".gitattributes").read_text().splitlines()
        for needed in ("/data/** -text", "/provenance/** -text", "/SHA256SUMS -text"):
            self.assertIn(needed, lines)


if __name__ == "__main__":
    unittest.main()
