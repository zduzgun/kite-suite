"""Plan 6 Görev 8: imajda koşacak KITE test modülleri (DESIGN_D 3 R0; tasarım netleştirmesi 2).

Kural: test modülünün içe aktarma kapanışı EXCLUDED içindeki bir modüle dokunuyorsa dışarıda kalır. Test dosyasının bütün
içe aktarmaları (fonksiyon içindekiler dahil) sayılır; tools/ ve src/kitedock modüllerinden yalnız modül düzeyindekiler
özyinelemeli izlenir (fonksiyon içi tembel içe aktarmalar, ör. extra_terms içindeki aimnet, yalnız o fonksiyon çağrılınca koşar;
TRUBA ortamında hakem öznitelikleri aimnet olmadan çalıştı). Gerekçe: motor B (torch, aimnet), RMSD-Pred ve
LIPDock ikilisi kite.lock dışında. Çıktı: package/tests_in_image.txt (içeride olanlar; dışarıda olanlar yorum satırı)."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = ("torch", "aimnet", "warp", "nvalchemi", "kite_b", "kite_rmsdpred", "kite_lipdock", "kite_lipdock_gnn", "bench_f")


def _module_level(tree):
    stack = list(tree.body)
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody", "handlers"):
                stack.extend(getattr(n, field, []) or [])
        elif isinstance(n, ast.ExceptHandler):
            stack.extend(n.body)


def imports(path, all_levels=True):
    out = set()
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in (ast.walk(tree) if all_levels else _module_level(tree)):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                out.add(node.module.split(".")[0])
                if node.module.split(".")[0] == "kitedock":
                    out |= {f"kitedock.{node.module.split('.', 1)[1]}" if "." in node.module else f"kitedock.{a.name}" for a in node.names}
            elif node.level:
                out |= {f"kitedock.{node.module.split('.')[0]}" if node.module else f"kitedock.{a.name}" for a in node.names}
    return out


def _file(mod):
    if mod.startswith("kitedock."):
        p = ROOT / "src/kitedock" / f"{mod.split('.', 1)[1]}.py"
        return p if p.exists() else None
    p = ROOT / "tools" / f"{mod}.py"
    return p if p.exists() else None


def closure(path):
    seen, stack, chain = set(), [(Path(path), None)], {}
    while stack:
        p, parent = stack.pop()
        for m in imports(p, all_levels=parent is None):
            if m in seen:
                continue
            seen.add(m)
            chain[m] = parent or p.name
            f = _file(m)
            if f:
                stack.append((f, m))
    return seen, chain


def select():
    keep, out = [], []
    for t in sorted((ROOT / "tests").glob("test_*.py")):
        if t.name.startswith("test_package_"):          # paket testleri öz sınamaya her zaman ayrıca eklenir
            continue
        mods, chain = closure(t)
        bad = sorted(m for m in mods if m.split(".")[0] in EXCLUDED)
        if bad:
            out.append(f"# dışarıda: {t.name} ({bad[0]}, {chain[bad[0]]} üzerinden)")
        else:
            keep.append(t.name)
    return keep, out


def render():
    keep, out = select()
    return "\n".join(["# Plan 6 Görev 8: imajda koşan test modülleri (package/tools/select_image_tests.py; R0)", *keep, *out]) + "\n"


if __name__ == "__main__":
    dest = ROOT / "package/tests_in_image.txt"
    if dest.exists() and "--check" not in sys.argv:
        raise SystemExit(f"{dest} var")
    text = render()
    if "--check" in sys.argv:
        sys.exit(0 if dest.read_text(encoding="utf-8") == text else 1)
    dest.write_text(text, encoding="utf-8")
    print(text)
