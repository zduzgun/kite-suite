"""Plan 6 Görev 8: package/LICENSE (Apache-2.0, yerel birincil kaynaktan bayt bayt) ve package/THIRD_PARTY_LICENSES.

Kaynaklar yalnız yerel: iki ortamın dist-info lisans dosyaları ve METADATA lisans alanları, MMseqs2 sürüm arşivindeki
LICENSE.md, uv yönetimli CPython'un LICENSE.txt'i. Metni yerelde bulunmayan bileşen `# SOURCE_GAP:` ile işaretlenir."""
import email
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENVS = (Path.home() / "kite_wsl/venv", Path.home() / "lipdock_wsl/venv")
APACHE = Path.home() / "kite_wsl/venv/lib/python3.13/site-packages/packaging-26.3.dist-info/licenses/LICENSE.APACHE"
MMSEQS_TAR = Path.home() / "kite_wsl/downloads/mmseqs-linux-avx2-18-8cc5c.tar.gz"
PY_LICENSE = Path.home() / "lipdock_wsl/python/cpython-3.13.15-linux-x86_64-gnu/lib/python3.13/LICENSE.txt"
SEP = "\n" + "-" * 78 + "\n"


def lock_packages():
    out = {}
    for f in ("kite.lock", "prep.lock"):
        for l in (ROOT / "package/envs" / f).read_text(encoding="utf-8").splitlines():
            if l.strip() and not l.startswith("#"):
                n, v = l.split("==")
                out[n.lower()] = v
    return out


def dist_info(name, version):
    norm = name.replace("-", "_").lower()
    for v in VENVS:
        for d in (v / "lib/python3.13/site-packages").glob("*.dist-info"):
            if d.name.lower() == f"{norm}-{version}.dist-info".lower():
                return d
    return None


def section(name, version, lic_id, body):
    return f"=== {name} {version} ({lic_id}) ===\n{body.rstrip()}\n"


def pkg_section(name, version):
    d = dist_info(name, version)
    if d is None:
        return section(name, version, "?", f"# SOURCE_GAP: {name} {version} dist-info yerelde yok")
    meta = email.message_from_string((d / "METADATA").read_text(encoding="utf-8", errors="replace"))
    lic_id = meta.get("License-Expression") or \
        next((c.split("::")[-1].strip() for c in meta.get_all("Classifier", []) if c.startswith("License ::")), None) or \
        ((meta.get("License") or "?").splitlines() or ["?"])[0][:60]
    files = sorted([p for p in d.rglob("*") if p.is_file() and p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS"))])
    if files:
        body = SEP.join(f"[{p.relative_to(d).as_posix()}]\n" + p.read_text(encoding="utf-8", errors="replace") for p in files)
    else:
        decl = meta.get("License") or ", ".join(c for c in meta.get_all("Classifier", []) if c.startswith("License ::")) or "?"
        body = f"# SOURCE_GAP: {name} {version} tekerleği lisans metni dosyası içermiyor; METADATA bildirimi:\n{decl}"
    return section(name, version, lic_id, body)


RUST_VENDOR = Path.home() / "kite_wsl/package/rust_cache/vendor"


def rust_sections():
    """kite_core tekerleğine derlenen Rust kasaları (Cargo.lock; kaynak ve lisans metinleri cargo vendor klasöründen)."""
    import tomllib
    lock = tomllib.loads((ROOT / "rust/kite_core/Cargo.lock").read_text(encoding="utf-8"))
    out = []
    for pkg in sorted(lock["package"], key=lambda p: (p["name"], p["version"])):
        if pkg["name"] == "kite_core":
            continue
        d = next((c for c in (RUST_VENDOR / f"{pkg['name']}-{pkg['version']}", RUST_VENDOR / pkg["name"]) if c.is_dir()), None)
        if d is None:
            out.append(section(f"crate:{pkg['name']}", pkg["version"], "?", f"# SOURCE_GAP: {pkg['name']} {pkg['version']} vendor klasöründe yok"))
            continue
        meta = tomllib.loads((d / "Cargo.toml").read_text(encoding="utf-8")).get("package", {})
        lic = meta.get("license") or meta.get("license-file") or "?"
        files = sorted(p for p in d.iterdir() if p.is_file() and p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE")))
        body = SEP.join(f"[{p.name}]\n" + p.read_text(encoding="utf-8", errors="replace") for p in files) if files else \
            f"# SOURCE_GAP: {pkg['name']} {pkg['version']} kasası lisans metni dosyası içermiyor; Cargo.toml bildirimi: {lic}"
        out.append(section(f"crate:{pkg['name']}", pkg["version"], lic, body))
    return out


def main():
    (ROOT / "package/LICENSE").write_bytes(APACHE.read_bytes())
    parts = ["kite-judge 2.0.0 üçüncü taraf bileşenleri ve lisans metinleri (Plan 6 Görev 8 ve Plan 8 Görev 8, yerel kaynaklardan).\n"
             "Bölüm başlığı: === ad sürüm (lisans) ===\n"]
    for name, ver in sorted(lock_packages().items()):
        parts.append(pkg_section(name, ver))
    parts.append(section("autodock-vina", "1.2.7", "Apache-2.0",
                         "Ayrı, değiştirilmemiş ikili (vina, SHA256 f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644).\n"
                         "Lisans metni Apache-2.0: package/LICENSE ile aynı metin.\n"
                         "# SOURCE_GAP: Vina telif satırı yerel kaynakta yok (kaynak: https://github.com/ccsb-scripps/AutoDock-Vina, etiket v1.2.7)."))
    with tarfile.open(MMSEQS_TAR) as t:
        mm = t.extractfile("mmseqs/LICENSE.md").read().decode("utf-8", errors="replace")
    parts.append(section("mmseqs2", "18-8cc5c", "GPL-3.0",
                         "Ayrı, değiştirilmemiş ikili (mmseqs, SHA256 b7ef6e0e33df5dd4fa9cf988cbd8b4988c11a3a1255d2c377f13e1bb40c157fb), "
                         "mmseqs-linux-avx2-18-8cc5c.tar.gz sürüm arşivinden. Kaynak kod: https://github.com/soedinglab/MMseqs2 (etiket 18-8cc5c).\n"
                         + SEP + "[mmseqs/LICENSE.md]\n" + mm))
    parts += rust_sections()
    parts.append(section("cpython", "3.13.15", "PSF-2.0", "[lib/python3.13/LICENSE.txt]\n" + PY_LICENSE.read_text(encoding="utf-8", errors="replace")))
    (ROOT / "package/THIRD_PARTY_LICENSES").write_text("\n".join(parts), encoding="utf-8")
    gaps = [l for l in "\n".join(parts).splitlines() if l.startswith("# SOURCE_GAP")]
    print(len(parts) - 1, "bölüm;", len(gaps), "SOURCE_GAP")
    for g in gaps:
        print(g)


if __name__ == "__main__":
    main()
