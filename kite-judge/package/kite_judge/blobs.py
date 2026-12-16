"""CCD önbelleği arşivi: birden çok klasörün birleşimi, deterministik tar (sıralı ad, mtime 0, uid/gid 0, mod 644)."""
import io
import tarfile
from pathlib import Path

from .errors import PackageError


def pack_union(dirs, out_tar):
    """Klasörlerdeki düz dosyaların birleşimi; aynı ad farklı içerikse E_CCD_CONFLICT. Dönen: {ad: bayt sayısı}."""
    files = {}
    for d in dirs:
        for p in sorted(Path(d).iterdir()):
            if not p.is_file():
                continue
            data = p.read_bytes()
            if p.name in files and files[p.name] != data:
                raise PackageError("E_CCD_CONFLICT", f"{p.name} iki kaynakta farklı")
            files[p.name] = data
    out_tar = Path(out_tar)
    if out_tar.exists():
        raise FileExistsError(out_tar)
    with tarfile.open(out_tar, "w", format=tarfile.PAX_FORMAT) as t:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.uid, info.gid, info.mode = len(files[name]), 0, 0, 0, 0o644
            info.uname = info.gname = ""
            t.addfile(info, io.BytesIO(files[name]))
    return {k: len(v) for k, v in files.items()}


def unpack(tar_path, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as t:
        t.extractall(dest, filter="data")
