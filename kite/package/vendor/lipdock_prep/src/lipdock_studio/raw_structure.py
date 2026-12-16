"""Local PDB/mmCIF inventory and explicit structure selection, independent of Qt."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import string

import gemmi
from .protein_profiles import CSO_PROFILE, CSO_ELEMENTS

STANDARD = frozenset('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
COFACTORS = frozenset('HEM FAD FMN NAD NAP NDP ATP ADP GTP GDP SAM SAH COA PLP'.split())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_structure(path):
    path = Path(path)
    if path.suffix.lower() not in ('.pdb', '.cif', '.mmcif'):
        raise ValueError('Ham yapı PDB veya mmCIF olmalı.')
    data = path.read_bytes()
    if len(data) > 100_000_000:
        raise ValueError('Bu sürümde ham yapı sınırı 100 MB.')
    text = data.decode('utf-8-sig')
    if path.suffix.lower() == '.pdb':
        structure = gemmi.read_pdb_string(text)
    else:
        structure = gemmi.make_structure_from_block(gemmi.cif.read_string(text).sole_block())
    if not len(structure) or not sum(len(r) for m in structure for c in m for r in c):
        raise ValueError('Yapıda atom bulunamadı.')
    for m in structure:
        for c in m:
            for r in c:
                for a in r:
                    if not all(math.isfinite(x) for x in (*a.pos, a.occ)):
                        raise ValueError('Sonlu olmayan atom koordinatı veya occupancy.')
    structure.setup_entities()
    return structure, data


def selected_model(structure, model_index=0, assembly=''):
    if not 0 <= model_index < len(structure):
        raise ValueError('Seçilen model bulunamadı.')
    model = structure[model_index].clone()
    if assembly:
        matches = [a for a in structure.assemblies if a.name == assembly]
        if len(matches) != 1:
            raise ValueError('Biyolojik birim kaydı bulunamadı.')
        model = gemmi.make_assembly(matches[0], model, gemmi.HowToNameCopiedChain.AddNumber)
    return model


def residue_kind(residue):
    if residue.is_water():
        return 'water'
    if residue.entity_type == gemmi.EntityType.Polymer:
        return 'protein' if residue.name in STANDARD else 'unsupported_polymer'
    if residue.name in COFACTORS:
        return 'cofactor'
    heavy = [a for a in residue if not a.element.is_hydrogen]
    if len(heavy) == 1:
        return 'ion'
    return 'ligand'


def uid(ci, ri):
    return f'c{ci}/r{ri}'


def removal_policy(residue):
    """Explicit removal is limited to nonmetal, noncofactor small components."""
    kind=residue_kind(residue)
    if kind not in ('ligand','ion'):
        return False,'Polimer ve kofaktör çıkarılması ayrı kimyasal inceleme gerektirir.'
    if any(a.element.is_metal for a in residue):
        return False,'Metal içeren bileşen bu profilde çıkarılamaz; kimyasal inceleme gerekir.'
    return True,'Yardımcı bileşen politikasına göre çalışma kopyasından çıkarılabilir; biyolojik gereklilik değerlendirilmez.'


def inventory(path, model_index=0, assembly=''):
    structure, data = read_structure(path)
    model = selected_model(structure, model_index, assembly)
    residues = []
    for ci, chain in enumerate(model):
        for ri, residue in enumerate(chain):
            heavy = [a for a in residue if not a.element.is_hydrogen]
            removable,removal_reason=removal_policy(residue)
            residues.append(dict(uid=uid(ci, ri), chain_index=ci, chain=chain.name,
                removal_allowed=removable,removal_reason=removal_reason,
                residue=str(residue.seqid), name=residue.name, subchain=residue.subchain,
                label_seq=residue.label_seq, kind=residue_kind(residue), heavy_atoms=len(heavy),
                altlocs=sorted({a.altloc for a in residue if a.altloc != '\x00'}),
                occupancy=[min((a.occ for a in heavy), default=0), max((a.occ for a in heavy), default=0)],
                atoms=[dict(name=a.name, elem=a.element.name, xyz=list(a.pos),
                            altloc=a.altloc.replace('\x00', ''), occupancy=a.occ) for a in heavy]))
    return dict(source=str(Path(path).resolve()), source_sha256=digest(data),
                models=[str(m.num) for m in structure], model_index=model_index, assembly=assembly,
                assemblies=[dict(id=a.name, details=a.oligomeric_details) for a in structure.assemblies],
                chains=[dict(index=i, name=c.name) for i, c in enumerate(model)], residues=residues,
                connections=[dict(type=c.type.name, first=str(c.partner1), second=str(c.partner2)) for c in structure.connections])


def choose_atoms(residue, altloc):
    """One coherent conformer per residue; never mix highest occupancy atoms."""
    alternatives = {a.altloc for a in residue if a.altloc != '\x00'}
    if alternatives and altloc not in alternatives:
        raise ValueError(f'{residue.name} {residue.seqid}: altloc {altloc or "seçilmedi"}; mevcut: {sorted(alternatives)}')
    atoms = [a for a in residue if a.altloc in ('\x00', altloc)]
    names = [a.name for a in atoms]
    if len(set(names)) != len(names):
        raise ValueError(f'{residue.name} {residue.seqid}: tekrarlanan atom adı.')
    return atoms


def cso_peptide_connection(connection, model, chain_ids, altloc):
    """Only an observed adjacent C-N peptide LINK involving CSO is supported."""
    if connection.type.name!='Covale' or connection.asu!=gemmi.Asu.Same:return False
    partners=[]
    for address in (connection.partner1,connection.partner2):
        matches=[]
        for ci in chain_ids:
            chain=model[ci]
            if chain.name!=address.chain_name:continue
            for ri,r in enumerate(chain):
                if r.seqid!=address.res_id.seqid or r.name!=address.res_id.name:continue
                if r.entity_type!=gemmi.EntityType.Polymer or r.name not in STANDARD|{'CSO'}:continue
                for atom in choose_atoms(r,altloc):
                    if atom.name==address.atom_name and address.altloc in ('\x00',atom.altloc):matches.append((ci,ri,r,atom))
        if len(matches)!=1:return False
        partners.append(matches[0])
    a,b=partners
    if a[3].name=='N':a,b=b,a
    return (a[0]==b[0] and a[1]+1==b[1] and 'CSO' in (a[2].name,b[2].name)
            and a[3].name=='C' and b[3].name=='N' and 1.0<=a[3].pos.dist(b[3].pos)<=1.9)


def selection(path, *, model_index=0, assembly='', chains=None, altloc='', target='',
              remove_equivalent=True, remove_water=True, source_sha256=None, component_actions=None,
              component_policy='keep', receptor_profile='standard-v1'):
    """Return protein-only atoms and separately observed target, never a prepared claim."""
    structure, data = read_structure(path)
    if source_sha256 and digest(data) != source_sha256:
        raise ValueError('Ham kaynak değişti; yeniden yükleyin.')
    model = selected_model(structure, model_index, assembly)
    if receptor_profile not in ('standard-v1',CSO_PROFILE):raise ValueError('Bilinmeyen reseptör profili.')
    chain_ids = list(range(len(model))) if chains is None else list(chains)
    if not chain_ids or len(set(chain_ids)) != len(chain_ids) or any(i < 0 or i >= len(model) for i in chain_ids):
        raise ValueError('Geçerli en az bir zincir seçin.')
    if len(chain_ids) > 62:
        raise ValueError('PDBQT dönüşümünde en çok 62 zincir destekleniyor.')
    target_residue = None
    for ci in chain_ids:
        for ri, r in enumerate(model[ci]):
            if uid(ci, ri) == target:
                target_residue = r
    if target and target_residue is None:
        raise ValueError('Hedef ligand seçilen zincirlerde bulunamadı.')
    if target_residue is not None and residue_kind(target_residue) not in ('ligand', 'cofactor'):
        raise ValueError('Bu bileşen küçük molekül referansı olarak desteklenmiyor.')
    # Missing policy retains the pre-dev7 meaning for saved requests.
    if component_policy not in ('keep','exclude-auxiliary-v1'):
        raise ValueError('Bilinmeyen yardımcı bileşen politikası.')
    actions={} if component_actions is None else component_actions
    if not isinstance(actions,dict) or any(not isinstance(k,str) or v not in ('keep','remove') for k,v in actions.items()):
        raise ValueError('Bileşen kararları UID ve keep/remove değerlerinden oluşmalı.')
    components={uid(ci,ri):r for ci in chain_ids for ri,r in enumerate(model[ci])}
    for key,action in actions.items():
        if key not in components:raise ValueError('Bileşen kararı seçili model/zincirde bulunamadı: '+key)
        r=components[key]
        supported_cso=receptor_profile==CSO_PROFILE and r.name=='CSO' and r.entity_type==gemmi.EntityType.Polymer
        if residue_kind(r) in ('protein','water') or supported_cso or key==target or (remove_equivalent and target_residue is not None and r.name==target_residue.name):
            raise ValueError('Hedef, su veya protein için çelişen bileşen kararı: '+key)
        allowed,reason=removal_policy(r)
        if action=='remove' and not allowed:raise ValueError(f'{r.name} {r.seqid}: '+reason)
    # Covalent/disulfide chemistry needs a separate profile. Do not drop connectivity.
    supported_connections=[]
    unsupported_connections=[]
    for c in structure.connections:
        if c.type.name not in ('Covale','Disulf','MetalC'):continue
        if receptor_profile==CSO_PROFILE and not assembly and cso_peptide_connection(c,model,chain_ids,altloc):
            supported_connections.append(dict(type='peptide',first=str(c.partner1),second=str(c.partner2)))
        else:unsupported_connections.append(c)
    blockers = [f'Bağlantı incelemesi: {c.type.name} {c.partner1} / {c.partner2}' for c in unsupported_connections]
    protein = gemmi.Structure(); output_model = gemmi.Model('1')
    removed, mapping, retained, decisions, explicitly_removed = [], [], [], [], []
    target_atoms = []
    for output_ci, ci in enumerate(chain_ids):
        chain = model[ci]; out_chain = gemmi.Chain((string.ascii_uppercase + string.ascii_lowercase + string.digits)[output_ci])
        mapping.append(dict(source_chain_index=ci, source_chain=chain.name, output_chain=out_chain.name))
        seen_resids = set()
        previous_carbon = None
        for ri, r in enumerate(chain):
            key, kind = uid(ci, ri), residue_kind(r)
            if receptor_profile==CSO_PROFILE and kind=='unsupported_polymer' and r.name=='CSO':
                chosen_heavy=[a for a in choose_atoms(r,altloc) if not a.element.is_hydrogen]
                if assembly: blockers.append('CSO profili biyolojik assembly dönüşümünü henüz desteklemiyor.')
                if len(chosen_heavy)!=7 or {a.name:a.element.name for a in chosen_heavy}!=CSO_ELEMENTS:
                    blockers.append(f'{chain.name}/{r.seqid} CSO: yedi ağır atom adı/elementi yerel şablonla uyuşmuyor.')
                if any(a.occ<=0 for a in chosen_heavy):blockers.append('CSO ağır atom occupancy değeri pozitif olmalı.')
                neighbors=[chain[i] for i in (ri-1,ri+1) if 0<=i<len(chain)]
                if len(neighbors)!=2 or any(n.entity_type!=gemmi.EntityType.Polymer or n.name not in STANDARD|{'CSO'} for n in neighbors):
                    blockers.append('CSO profili yalnız iki protein komşusu olan zincir içi kalıntıyı destekler.')
                else:
                    atom_sets=[{a.name:a for a in choose_atoms(n,altloc)} for n in (neighbors[0],r,neighbors[1])]
                    try:
                        distances=[atom_sets[0]['C'].pos.dist(atom_sets[1]['N'].pos),atom_sets[1]['C'].pos.dist(atom_sets[2]['N'].pos)]
                        if not all(1.0<=d<=1.9 for d in distances):raise ValueError()
                    except (KeyError,ValueError):blockers.append('CSO iki taraflı peptit bağlantısı eksik/uyumsuz.')
                kind='protein'
            if key == target:
                target_atoms = [dict(name=a.name, elem=a.element.name, xyz=list(a.pos), occupancy=a.occ)
                                for a in choose_atoms(r, altloc) if not a.element.is_hydrogen]
            is_target = key == target or (remove_equivalent and target_residue is not None and r.name == target_residue.name and kind in ('ligand', 'cofactor'))
            if is_target or (kind == 'water' and remove_water):
                removed.append(dict(uid=key, name=r.name, reason='target' if is_target else 'water')); continue
            if kind != 'protein':
                if kind!='water':
                    auto_remove=component_policy=='exclude-auxiliary-v1' and removal_policy(r)[0]
                    decision=dict(uid=key,name=r.name,chain=chain.name,residue=str(r.seqid),kind=kind,
                                  action=actions.get(key,'remove' if auto_remove else 'keep'),
                                  origin='explicit-user' if key in actions else ('automatic-policy' if auto_remove else 'default-keep'))
                    decisions.append(decision)
                    if decision['action']=='remove':
                        atoms=[dict(name=a.name,elem=a.element.name,xyz=list(a.pos),altloc=a.altloc.replace('\x00',''),occupancy=a.occ) for a in r]
                        reason='explicit-component-removal' if key in actions else 'automatic-component-removal'
                        removed.append(dict(**decision,reason=reason,atoms=atoms))
                        explicitly_removed.extend(a for a in atoms if a['elem'] not in ('H','D'))
                        continue
                blockers.append(f'{chain.name}/{r.seqid} {r.name}: {kind}, desteklenen protein profilinin dışında.'); continue
            if str(r.seqid) in seen_resids:
                raise ValueError('Aynı zincirde tekrarlanan kalıntı kimliği.')
            seen_resids.add(str(r.seqid))
            if not -999 <= r.seqid.num <= 9999:
                raise ValueError('Kalıntı numarası PDBQT alanına sığmıyor.')
            out_residue = r.clone()
            while len(out_residue): del out_residue[-1]
            out_residue.het_flag = 'A'
            chosen=choose_atoms(r, altloc)
            nitrogen=next((a for a in chosen if a.name=='N'),None)
            if previous_carbon is not None and nitrogen is not None and not 1.0 <= previous_carbon.dist(nitrogen.pos) <= 1.9:
                blockers.append(f'{chain.name}/{r.seqid}: peptit zinciri kopuk; eksik yapı incelemesi gerekiyor.')
            previous_carbon=next((a.pos for a in chosen if a.name=='C'),None)
            for a in chosen:
                if a.element.is_hydrogen: continue
                if len(a.name) > 4 or any(abs(x) >= 1000 for x in a.pos):
                    raise ValueError('Atom adı/koordinatı PDB alanına sığmıyor.')
                atom = a.clone(); atom.altloc = '\x00'; out_residue.add_atom(atom)
                retained.append(dict(uid=key, atom=a.name, elem=a.element.name, xyz=list(a.pos),
                    output_chain=out_chain.name, output_residue=str(r.seqid), residue_name=r.name))
            out_chain.add_residue(out_residue)
        if len(out_chain): output_model.add_chain(out_chain)
    if not retained:
        raise ValueError('Seçimde desteklenen protein atomu yok.')
    if any(math.dist(a['xyz'],p['xyz'])<1.8 for a in explicitly_removed for p in retained):
        blockers.append('Çıkarılması seçilen bileşen proteine <1.8 Å yakın; olası kovalent bağlantı/çakışma incelemesi gerekir.')
    protein.add_model(output_model)
    protein.assign_serial_numbers()
    if any(a['occupancy']<=0 for a in target_atoms):blockers.append('Referansın sıfır occupancy atomları var; gözlenen tam referans kabul edilmedi.')
    for a in target_atoms:
        if any(math.dist(a['xyz'],p['xyz'])<1.8 for p in retained):
            blockers.append('Hedef-protein mesafesi <1.8 Å; olası kovalent bağlantı/çakışma incelemesi gerekiyor.');break
    sulfurs=[a for a in retained if a['residue_name']=='CYS' and a['atom']=='SG']
    if any(math.dist(a['xyz'],b['xyz'])<2.3 for i,a in enumerate(sulfurs) for b in sulfurs[i+1:]):
        blockers.append('Olası disülfid bağlantısı; bu hazırlık profilinde inceleme gerekiyor.')
    return dict(protein_pdb=protein.make_minimal_pdb(), protein_atoms=retained, target_atoms=target_atoms,
                target_name=target_residue.name if target_residue is not None else '',
                removed=removed, component_decisions=decisions, supported_connections=supported_connections,blockers=blockers, chain_mapping=mapping, source_sha256=digest(data),
                protocol=dict(model_index=model_index, assembly=assembly, chains=chain_ids, altloc=altloc,
                              target=target, remove_equivalent=remove_equivalent, remove_water=remove_water,component_actions=dict(actions),component_policy=component_policy,receptor_profile=receptor_profile,
                              structure_context='holo-derived' if target else 'raw-selected'))


def surrounding_box(atoms, padding=5.0):
    if not atoms or not math.isfinite(padding) or padding <= 0:
        raise ValueError('Kutu için atomlar ve pozitif kenar payı gerekiyor.')
    points = [a['xyz'] for a in atoms]
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return dict(center_A=[(a+b)/2 for a,b in zip(lo,hi)], size_A=[b-a+2*padding for a,b in zip(lo,hi)])
