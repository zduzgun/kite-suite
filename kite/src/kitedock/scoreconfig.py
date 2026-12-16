"""Motor B yapılandırması (Plan 4 Görev 2): skor ve sıralama müdahalelerinin tek anahtarı.

Varsayılan `ScoreConfig.motor_a()` motor A'dır ve motor A çıktısı bit düzeyinde aynı kalır. Nesne yalnız parametre
taşır; davranış ilgili görevlerde eklenir (torsiyon kaynağı Görev 3 ve 3b, kesin cila Görev 4, ek terimler ve son
sıralama Görev 5 ve 9). Tanınmayan alan ya da değer ValueError verir; sessizce yok sayılmaz.
"""
import hashlib
import json
import math
from dataclasses import dataclass, fields

from .reference import TERM_KEYS

TORSION_SOURCES = ("mmff", "tripos", "etkdg")   # torsion.SOURCES ile aynı olmalı (testle sınanır)
POLISH_KINDS = ("grid", "exact")
EXTRA_TERMS = ("strain_mmff", "strain_aimnet2", "desolv", "elec")
RANK_KEYS = tuple(TERM_KEYS) + EXTRA_TERMS      # sıralama puanı: ChemPLP terimleri ve ek terimler


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class ScoreConfig:
    torsion: str = "mmff"                 # "mmff" | "tripos" | "etkdg"
    polish: str = "grid"                  # "grid" | "exact"
    polish_evals: int = 5000
    rank_weights: dict = None             # dict[str, float] | None (None: ChemPLP terimlerinin toplamı, motor A)
    extra_terms: tuple = ()               # alt kümesi: strain_mmff, strain_aimnet2, desolv, elec

    def __post_init__(self):
        if self.torsion not in TORSION_SOURCES:
            raise ValueError(f"torsion {self.torsion!r}: beklenen {TORSION_SOURCES}")
        if self.polish not in POLISH_KINDS:
            raise ValueError(f"polish {self.polish!r}: beklenen {POLISH_KINDS}")
        if not isinstance(self.polish_evals, int) or isinstance(self.polish_evals, bool) or self.polish_evals < 1:
            raise ValueError(f"polish_evals pozitif tam sayı olmalı: {self.polish_evals!r}")
        rw = self.rank_weights
        if rw is not None:
            if not isinstance(rw, dict):
                raise ValueError(f"rank_weights sözlük ya da None olmalı: {rw!r}")
            for k, v in rw.items():
                if k not in RANK_KEYS:
                    raise ValueError(f"rank_weights anahtarı {k!r} bilinmiyor: beklenen {RANK_KEYS}")
                if not _number(v) or not math.isfinite(v):
                    raise ValueError(f"rank_weights[{k!r}] sonlu sayı olmalı: {v!r}")
            object.__setattr__(self, "rank_weights", {str(k): float(v) for k, v in rw.items()})
        et = self.extra_terms
        if isinstance(et, str) or not isinstance(et, (list, tuple)):
            raise ValueError(f"extra_terms liste ya da demet olmalı: {et!r}")
        if any(t not in EXTRA_TERMS for t in et) or len(set(et)) != len(et):
            raise ValueError(f"extra_terms {tuple(et)!r}: tekrarsız ve {EXTRA_TERMS} içinden olmalı")
        object.__setattr__(self, "extra_terms", tuple(et))

    @classmethod
    def motor_a(cls):
        return cls()

    def to_dict(self):
        return dict(torsion=self.torsion, polish=self.polish, polish_evals=self.polish_evals,
                    rank_weights=None if self.rank_weights is None else dict(self.rank_weights),
                    extra_terms=list(self.extra_terms))

    @classmethod
    def from_dict(cls, d):
        """Eksik alan varsayılan (motor A) olur; bilinmeyen alan ValueError."""
        if not isinstance(d, dict):
            raise ValueError(f"ScoreConfig sözlükten kurulur: {type(d).__name__}")
        known = {f.name for f in fields(cls)}
        extra = sorted(set(d) - known)
        if extra:
            raise ValueError(f"ScoreConfig bilinmeyen alan: {extra}")
        return cls(**d)

    def digest(self):
        """Sıralı anahtarlı JSON'un SHA256'sının ilk 16 karakteri."""
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:16]
