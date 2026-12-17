"""Materialize the archived, prepared-input Linux source without changing the study build."""
from pathlib import Path
import argparse
import hashlib
import shutil

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('edition', choices=('matrix', 'plus'))
parser.add_argument('destination', type=Path, help='new directory outside the source tree')
args = parser.parse_args()
dest = args.destination.resolve()
if root in (dest, *dest.parents):
    parser.error('Choose a destination outside the source tree.')
layers = [root / 'replay' / 'matrix', root]
if args.edition == 'plus':
    layers.insert(0, root / 'replay' / 'plus')
manifest = root / 'replay' / (args.edition + '.sha256')
files = []
for line in manifest.read_text(encoding='utf-8').splitlines():
    digest, name = line.split('  ', 1)
    if Path(name).is_absolute() or '..' in Path(name).parts or Path(name).drive:
        parser.error('Invalid path in manifest.')
    source = next((layer / name for layer in layers if (layer / name).is_file()), None)
    if not source or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        parser.error('Missing or changed source file ' + name)
    files.append((source, dest / name))
dest.mkdir(parents=True, exist_ok=False)
for source, target in files:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
print(f'{args.edition} | {len(files)} files verified | {dest}')
