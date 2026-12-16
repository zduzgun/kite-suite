"""Kırpılmış hedeften Boltz-2 öznitelikleri (Plan 2 Görev 4).

`Boltz2Featurizer.process` çağrısı `boltz/data/module/inferencev2.py:276-293` ile aynı argümanlarla yapılır.
Öznitelikleyici `ref_pos`'a küresel torch CPU RNG'sinden katı artırım uygular (`featurizerv2.py:1494-1500`,
Görev 1 bulgusu); belirlenimcilik için çağrı `torch.random.fork_rng` içinde koşu tohumuyla yapılır. Sessiz yedek
yoktur: her hata `E_FEATURIZE`.

Kırpma yapı düzeyinde yapıldığı için öznitelik atom sırası kırpılmış yapının atom sırasıyla aynıdır; sabit atom
maskesi ve koordinatları bu sırayla (dolgu dahil) döndürülür.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from kite2.engine.driver import E_FEATURIZE, FEATURIZER_SEED, EngineError, collate_one
from kite2.engine.structure import KiteTarget


@dataclass
class Features:
    batch: dict  # yığın boyu 1, CPU
    fixed_mask: torch.Tensor  # (1, M_pad) bool, sabit (bilinen koordinatlı) atomlar
    fixed_coords: torch.Tensor  # (1, M_pad, 3) float32, reseptör çerçevesi; sabit olmayanlarda 0
    query_atoms: torch.Tensor  # (n_query,) long: Boltz sorgu ligandı atomlarının öznitelik indeksleri
    query_tokens: torch.Tensor  # (n_query,) long: sorgu ligandı belirteçleri (atom başına bir belirteç)


def dummy_msa_by_res_idx(residues: np.ndarray):
    """KITE2: `boltz/data/feature/featurizerv2.py:190-211` `dummy_msa` kopyası; kalıntılar sıra yerine kendi
    `res_idx` konumlarına yerleştirilir. Boltz MSA sütununu `res_start + res_idx` ile okur (`:566`); kaynakta
    `res_idx` tam dizideki konumdur, boşluklu numaralamada sıralı sahte MSA dizinin dışına taşar. Bitişik ve
    0'dan başlayan `res_idx`'te sonuç kaynakla aynıdır. Boşluk konumları hiçbir belirteç tarafından okunmaz;
    boşluk simgesiyle doldurulur."""
    from boltz.data import const
    from boltz.data.types import MSA, MSADeletion, MSAResidue, MSASequence

    idx = residues["res_idx"].astype(np.int64)
    if len(idx) and idx.min() < 0:
        raise ValueError("negatif res_idx")
    n = int(idx.max()) + 1 if len(idx) else 0
    types = np.full(n, const.token_ids["-"], dtype=residues["res_type"].dtype)
    types[idx] = residues["res_type"]
    return MSA(residues=np.array(list(types), dtype=MSAResidue),
               deletions=np.array([], dtype=MSADeletion),
               sequences=np.array([(0, -1, 0, n, 0, 0)], dtype=MSASequence))


@contextmanager
def _patched_dummy_msa():
    from boltz.data.feature import featurizerv2

    original = featurizerv2.dummy_msa
    featurizerv2.dummy_msa = dummy_msa_by_res_idx
    try:
        yield
    finally:
        featurizerv2.dummy_msa = original


def molecules_for(kt: KiteTarget, canonicals: dict, mol_dir) -> dict:
    from boltz.data.mol import load_molecules

    molecules = dict(canonicals)
    molecules.update(kt.target.extra_mols)
    names = set(kt.target.structure.residues["name"].tolist()) - set(molecules)
    molecules.update(load_molecules(mol_dir, names))
    return molecules


def featurize(kt: KiteTarget, seed: int, molecules: dict) -> Features:
    from boltz.data import const
    from boltz.data.feature.featurizerv2 import Boltz2Featurizer
    from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
    from boltz.data.types import Input

    tgt = kt.target
    try:
        data = Input(tgt.structure, {}, record=tgt.record, residue_constraints=tgt.residue_constraints,
                     templates=None, extra_mols=tgt.extra_mols)
        tokenized = Boltz2Tokenizer().tokenize(data)
        options = tgt.record.inference_options
        with torch.random.fork_rng(devices=[]), _patched_dummy_msa():
            torch.manual_seed(int(seed))
            features = Boltz2Featurizer().process(
                tokenized, molecules=molecules, random=np.random.default_rng(FEATURIZER_SEED), training=False,
                max_atoms=None, max_tokens=None, max_seqs=const.max_msa_seqs, pad_to_max_seqs=False,
                single_sequence_prop=0.0, compute_frames=True,
                inference_pocket_constraints=options.pocket_constraints if options else None,
                inference_contact_constraints=options.contact_constraints if options else None,
                compute_constraint_features=True, override_method=None, compute_affinity=False)
    except Exception as e:  # noqa: BLE001
        raise EngineError(f"{E_FEATURIZE}: {type(e).__name__}: {e}") from e
    features["record"] = tgt.record

    n_atoms = len(tgt.structure.atoms)
    pad = features["atom_pad_mask"]
    if int(pad.sum()) != n_atoms:
        raise EngineError(f"{E_FEATURIZE}: öznitelik atom sayısı {int(pad.sum())} != yapı {n_atoms}")
    # Belirteçler zincir ve kalıntı sırasıyla bütün atomları kapsar; öznitelik atom i = yapı atom i.
    starts = np.concatenate([np.arange(int(t["atom_idx"]), int(t["atom_idx"]) + int(t["atom_num"]))
                             for t in tokenized.tokens])
    if not np.array_equal(starts, np.arange(n_atoms)):
        raise EngineError(f"{E_FEATURIZE}: belirteç atom sırası yapı sırasından farklı")

    m_pad = pad.shape[0]
    fixed_mask = torch.zeros(m_pad, dtype=torch.bool)
    fixed_mask[:n_atoms] = torch.from_numpy(kt.known_mask)
    fixed_coords = torch.zeros(m_pad, 3, dtype=torch.float32)
    fixed_coords[:n_atoms] = torch.from_numpy(kt.known_coords.astype(np.float32))
    fixed_coords[~fixed_mask] = 0.0

    st = tgt.structure
    q = [c for c in st.chains if str(c["name"]) == kt.query_chain][0]
    query_atoms = torch.arange(int(q["atom_idx"]), int(q["atom_idx"]) + int(q["atom_num"]), dtype=torch.long)
    if bool(fixed_mask[query_atoms].any()):
        raise EngineError(f"{E_FEATURIZE}: sorgu ligandı atomu sabit işaretli")
    query_tokens = torch.nonzero(torch.from_numpy(tokenized.tokens["asym_id"] == int(q["asym_id"]))).flatten()
    if len(query_tokens) != len(query_atoms):
        raise EngineError(f"{E_FEATURIZE}: sorgu belirteç sayısı atom sayısından farklı")
    return Features(batch=collate_one(features), fixed_mask=fixed_mask[None], fixed_coords=fixed_coords[None],
                    query_atoms=query_atoms, query_tokens=query_tokens.long())
