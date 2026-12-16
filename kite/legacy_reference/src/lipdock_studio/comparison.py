"""Exact heavy-atom graph mappings, receptor-frame RMSD, never a ligand fit."""
from collections import OrderedDict
import numpy as np
from rdkit import Chem

from .models import ComparisonReason as Reason, ComparisonResult, MoleculeRecord, MoleculeRole
from .molecules import DataError, heavy_molecule, to_rdkit


MESSAGES = {
    Reason.MISSING_REFERENCE: 'Referans yok.',
    Reason.WRONG_INPUT_TYPE: 'MoleculeRecord türünde girdi gerekli.',
    Reason.WRONG_ROLE: 'Docked poz ve gözlenen referans rolleri gerekli.',
    Reason.INCOMPLETE_ATOMS: 'Ağır atom kapsamı eksik veya atom sayıları farklı.',
    Reason.FRAME_UNKNOWN: 'Ortak reseptör koordinat çerçevesinin kaynağı belgelenmemiş.',
    Reason.FRAME_MISMATCH: 'Koordinat çerçeveleri farklı; protein hizalaması uygulanmadı.',
    Reason.DIFFERENT_CHEMISTRY: 'Kimyasal graf, bağ mertebesi, yük, izotop veya stereo uyumsuz.',
    Reason.STEREO_UNSPECIFIED: 'Potansiyel stereokimya tam belirtilmemiş.',
    Reason.MAPPING_LIMIT: 'Tam atom eşleme sayısı sınırı aşıldı; yaklaşık RMSD verilmedi.',
    Reason.INVALID_MOLECULE: 'Moleküler kayıt geçersiz.',
}


def atom_signature(atom):
    return (atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(),
            atom.GetTotalNumHs(), atom.GetNumRadicalElectrons(), atom.GetIsAromatic())


class ReferenceComparator:
    def __init__(self, *, max_mappings=4096, cache_size=256):
        if type(max_mappings) is not int or max_mappings < 1:
            raise ValueError('max_mappings pozitif tamsayı olmalı')
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError('cache_size negatif olmayan tamsayı olmalı')
        self.max_mappings, self.cache_size = max_mappings, cache_size
        self._cache = OrderedDict()

    def compare(self, pose, reference):
        def unavailable(reason):
            return ComparisonResult(reason, MESSAGES[reason],
                pose_fingerprint=pose.fingerprint if isinstance(pose, MoleculeRecord) else None,
                reference_fingerprint=reference.fingerprint if isinstance(reference, MoleculeRecord) else None)

        if reference is None:
            return unavailable(Reason.MISSING_REFERENCE)
        if not isinstance(pose, MoleculeRecord) or not isinstance(reference, MoleculeRecord):
            return unavailable(Reason.WRONG_INPUT_TYPE)
        key = (pose.fingerprint, reference.fingerprint, self.max_mappings,
               'heavy_exact_graph_stereo_receptor_frame_no_fit_v1')
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        result = self._compare(pose, reference, unavailable)
        if self.cache_size:
            self._cache[key] = result
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def _compare(self, pose, reference, unavailable):
        if pose.role != MoleculeRole.DOCKED or reference.role != MoleculeRole.REFERENCE:
            return unavailable(Reason.WRONG_ROLE)
        if not pose.complete or not reference.complete:
            return unavailable(Reason.INCOMPLETE_ATOMS)
        if not pose.frame.documented or not reference.frame.documented:
            return unavailable(Reason.FRAME_UNKNOWN)
        if (pose.frame.frame_id, pose.frame.receptor_sha256, pose.frame.unit) != (
                reference.frame.frame_id, reference.frame.receptor_sha256, reference.frame.unit):
            return unavailable(Reason.FRAME_MISMATCH)
        try:
            query, native = [heavy_molecule(to_rdkit(m)) for m in (pose, reference)]
            if query.GetNumAtoms() != native.GetNumAtoms():
                return unavailable(Reason.INCOMPLETE_ATOMS)
            for mol in (query, native):
                if any(s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)):
                    return unavailable(Reason.STEREO_UNSPECIFIED)
            if Chem.MolToSmiles(query, isomericSmiles=True) != Chem.MolToSmiles(native, isomericSmiles=True):
                return unavailable(Reason.DIFFERENT_CHEMISTRY)
            matches = native.GetSubstructMatches(query, uniquify=False, useChirality=True,
                                                 maxMatches=self.max_mappings + 1)
            if len(matches) > self.max_mappings:
                return unavailable(Reason.MAPPING_LIMIT)
            # Full-graph identity also constrains hydrogen counts and chemical state.
            matches = [m for m in matches if all(atom_signature(a) == atom_signature(native.GetAtomWithIdx(m[a.GetIdx()]))
                                                 for a in query.GetAtoms())]
            if not matches:
                return unavailable(Reason.DIFFERENT_CHEMISTRY)
            x, y = query.GetConformer().GetPositions(), native.GetConformer().GetPositions()
            scored = [(float(np.sqrt(np.mean(np.sum((x - y[list(m)]) ** 2, axis=1)))), m) for m in matches]
            rmsd, mapping = min(scored, key=lambda item: (item[0], item[1]))
            pairs = tuple((query.GetAtomWithIdx(i).GetIntProp('_studio_source_index'),
                           native.GetAtomWithIdx(j).GetIntProp('_studio_source_index')) for i, j in enumerate(mapping))
            return ComparisonResult(Reason.OK, 'Ağır atom RMSD; reseptör çerçevesinde, ligand fit uygulanmadı.',
                                    rmsd, pairs, len(matches), pose.fingerprint, reference.fingerprint)
        except (DataError, ValueError, RuntimeError):
            return unavailable(Reason.INVALID_MOLECULE)
