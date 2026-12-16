"""R04-PB0: PoseBusters V1 hazirlik fizibilite pilotu.

Docking yok. Referans motor, eski bankalar ve sonuclar degismez. Her olgu paydada kalir.
Gozlenen kristal poz yalniz referans ve kutu sinirlari icin okunur; sorgu yalniz kimyasal graftan uretilir.
Platformdan bagimsiz: yorumlayici sys.executable olarak kaydedilir (WSL hedefi).
"""
import argparse, datetime as dt, hashlib, io, json, platform, sys, time, zipfile, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'tools'))
from vina_comparison_study import read, write, sha  # noqa: E402

SOURCE = ROOT/'data/benchmark_bank/posebusters_v1/source'
ZIP = SOURCE/'posebusters_paper_data.zip'
ZIP_SHA = '495a8f432ee5612c0dfa3cc582829f112bfca3c29dddc2db2c3a8dc7609e721c'
SEEDS = (20260926, 20260927, 20260928)
PADDING_A = 5.0
N_PILOT = 20
SALT = 'R04-PB0:'
METALS = {'Na','Mg','K','Ca','Mn','Fe','Co','Ni','Cu','Zn','Cd'}
POCKET_KEEP_A = 6.0
COVALENT_A = 2.0
CASE_TIMEOUT_S = 900


def order_key(ident):
    return hashlib.sha256((SALT+ident).encode()).hexdigest()


def environment():
    import importlib.metadata as md
    pk = {}
    for n in ('numpy','scipy','rdkit','gemmi','meeko','openmm','pdbfixer'):
        try: pk[n] = md.version(n)
        except md.PackageNotFoundError: pk[n] = None
    return dict(executable=sys.executable, python=platform.python_version(), platform=platform.platform(), packages=pk)


def protocol(out_parent, full=False):
    assert sha(ZIP) == ZIP_SHA, 'Kaynak arsiv hash degisti'
    z = zipfile.ZipFile(ZIP)
    ids = z.read('posebusters_benchmark_set_ids.txt').decode().split()
    assert len(ids) == len(set(ids)) == 428
    selected = sorted(ids, key=order_key) if full else sorted(ids, key=order_key)[:N_PILOT]
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path(out_parent)/(f'{stamp}_pb1_full' if full else f'{stamp}_pb0_pilot'); out.mkdir(parents=True, exist_ok=False)
    write(out/'protocol.json', dict(
        id='R04-PB1' if full else 'R04-PB0', type='preparation of all 428 cases; no docking' if full else 'preparation feasibility pilot; no docking',
        source=dict(zip=str(ZIP.relative_to(ROOT)), sha256=ZIP_SHA, set='PoseBusters Benchmark V1, 428 cases'),
        selection=dict(rule=('all 428 ids, processed in sha256 order of "'+SALT+'"+id' if full else f'first {N_PILOT} ids by sha256("{SALT}"+id); fixed before any preparation'), ids=selected),
        query=dict(source='heavy-atom graph of reference SDF only; independent_query ETKDGv3+MMFF', seeds=list(SEEDS),
                   ligand_start_conf_used=False),
        receptor=dict(source='PoseBusters protein.pdb (no solvent, cofactors retained)',
                      components=f'keep polymer, metals, raw_structure.COFACTORS, and any component within {POCKET_KEEP_A} A of reference heavy atoms; keep covalently linked components (LINK records, else polymer heavy-atom contact <= {COVALENT_A} A); remove other components only if raw_structure.removal_policy allows (B-panel precedent); every decision recorded',
                      repair='PDBFixer missing heavy atoms of observed residues only; no loops, no terminal OXT',
                      typing='b_ccd_receptor.prepare: Meeko named templates, else RCSB CCD named graph cached in study; zero partial charges (LPI/Vina scores do not use them)'),
        isolation=f'each case in a child process, timeout {CASE_TIMEOUT_S} s; crash/timeout recorded as failure',
        box=dict(rule=f'reference ligand heavy atoms +{PADDING_A} A each face; full edge lengths'),
        parsers=['lipdock 0.2.1 Receptor.from_pdbqt', 'lipdock_research GenericMetalReceptor.from_pdbqt (0.2.1-m1)'],
        denominator='all selected cases; failures retained with stage and reason',
        environment=environment(), tool_sha256=sha(__file__)))
    print('PROTOCOL', out); return out


def prepare_case(z, ident, folder):
    import numpy as np
    from rdkit import Chem
    from scipy.spatial import cKDTree
    from pdbfixer import PDBFixer
    from openmm import app, Platform
    from lipdock.chemistry import Receptor
    from lipdock_research.metal_receptor import GenericMetalReceptor
    from lipdock_studio.preparation import independent_query, write_sdf
    from vina_comparison_study import ligand_gate
    from b_panel_extended_preparation import atoms

    res = dict(id=ident, status='failed'); stage = 'extract'; t0 = time.perf_counter()
    try:
        folder.mkdir(parents=True, exist_ok=False)
        base = f'posebusters_benchmark_set/{ident}/{ident}_'
        (folder/'protein.pdb').write_bytes(z.read(base+'protein.pdb'))
        (folder/'reference_ligand.sdf').write_bytes(z.read(base+'ligand.sdf'))
        res['input_sha256'] = {n: sha(folder/n) for n in ('protein.pdb','reference_ligand.sdf')}

        stage = 'reference'
        ref = Chem.MolFromMolFile(str(folder/'reference_ligand.sdf'), removeHs=False, sanitize=True)
        if ref is None: raise ValueError('Reference SDF unreadable')
        Chem.AssignStereochemistryFrom3D(ref)
        if len(Chem.GetMolFrags(ref)) != 1: raise ValueError('Multi-fragment reference ligand')
        heavy = Chem.RemoveHs(ref)
        unassigned = [c for c in Chem.FindMolChiralCenters(heavy, includeUnassigned=True, useLegacyImplementation=False) if c[1] == '?']
        if unassigned: raise ValueError(f'Unassigned stereocenters {unassigned}')
        ref_xyz = heavy.GetConformer().GetPositions()
        ref_smiles = Chem.MolToSmiles(heavy, isomericSmiles=True)
        res.update(heavy_atoms=heavy.GetNumHeavyAtoms(), reference_smiles=ref_smiles)

        stage = 'query'
        graph = Chem.Mol(heavy); graph.RemoveAllConformers(); errors = []
        for seed in SEEDS:
            try: query = independent_query(graph, seed); break
            except ValueError as e: errors.append(f'{seed}: {e}')
        else: raise ValueError('Query generation failed: '+'; '.join(errors))
        write_sdf(folder/'query.sdf', query)
        if Chem.MolToSmiles(Chem.RemoveHs(query), isomericSmiles=True) != ref_smiles: raise ValueError('Query graph differs from reference graph')
        qt, gate = ligand_gate(folder/'query.sdf'); (folder/'query.pdbqt').write_text(qt, encoding='utf-8')
        res.update(query_seed=seed, query_seed_failures=errors, ligand_gate=gate)

        stage = 'receptor_selection'
        import gemmi
        from lipdock_studio.raw_structure import residue_kind, removal_policy, COFACTORS
        text = (folder/'protein.pdb').read_text(encoding='utf-8')
        st = gemmi.read_pdb_string(text); st.setup_entities()
        tree = cKDTree(ref_xyz); decisions = []; drop = set()
        linked = set()
        for c in st.connections:
            if c.type.name in ('Covale', 'Disulf'):
                for q in (c.partner1, c.partner2): linked.add((q.chain_name, str(q.res_id.seqid.num), q.res_id.name))
        poly_xyz = np.array([list(a.pos) for ch in st[0] for rr in ch if residue_kind(rr) in ('protein', 'unsupported_polymer') for a in rr if not a.element.is_hydrogen])
        poly_tree = cKDTree(poly_xyz)
        for chain in st[0]:
            for r in chain:
                kind = residue_kind(r)
                if kind in ('protein', 'unsupported_polymer'): continue
                key = (chain.name, str(r.seqid.num)+(r.seqid.icode.strip() if r.seqid.icode != ' ' else ''), r.name)
                xyz = np.array([list(a.pos) for a in r if not a.element.is_hydrogen])
                d = float(tree.query(xyz)[0].min()) if len(xyz) else float('inf')
                metal = any(a.element.is_metal for a in r)
                if kind == 'water': action, why = 'remove', 'water'
                elif metal: action, why = 'retain', 'metal-containing component'
                elif r.name in COFACTORS: action, why = 'retain', 'listed cofactor'
                elif (key[0], str(r.seqid.num), key[2]) in linked: action, why = 'retain', 'covalently linked component (LINK record)'
                elif len(xyz) and float(poly_tree.query(xyz)[0].min()) <= COVALENT_A: action, why = 'retain', f'covalently linked component (polymer contact <= {COVALENT_A} A; no LINK records in source)'
                elif d <= POCKET_KEEP_A: action, why = 'retain', f'pocket component within {POCKET_KEEP_A} A'
                elif removal_policy(r)[0]: action, why = 'remove', 'auxiliary nonmetal noncofactor component outside pocket (B-panel policy)'
                else: action, why = 'retain', 'removal not allowed by policy'
                decisions.append(dict(chain=key[0], resseq=key[1], name=key[2], kind=kind, metal=metal, min_distance_to_reference_A=(round(d, 3) if d != float('inf') else None), action=action, reason=why))
                if action == 'remove': drop.add(key)
        kept = [l for l in text.splitlines() if not (l.startswith(('ATOM  ', 'HETATM')) and (l[21], l[22:27].strip(), l[17:20].strip()) in drop)]
        kept = [l for l in kept if l.startswith(('ATOM  ', 'HETATM', 'TER', 'END'))]
        selected = '\n'.join(kept)+'\n'; (folder/'selected.pdb').write_text(selected, encoding='utf-8')
        res['component_decisions'] = decisions
        original = atoms(selected)

        stage = 'pdbfixer'
        fixer = PDBFixer(pdbfile=io.StringIO(selected), platform=Platform.getPlatformByName('CPU'))
        fixer.missingResidues = {}; fixer.findMissingAtoms(); fixer.missingTerminals = {}
        added = sum(len(a) for a in fixer.missingAtoms.values()); fixer.addMissingAtoms(seed=SEEDS[0])
        s = io.StringIO(); app.PDBFile.writeFile(fixer.topology, fixer.positions, s, keepIds=True); fixed = s.getvalue()
        (folder/'repaired.pdb').write_text(fixed, encoding='utf-8'); repaired = atoms(fixed)
        if not set(original) <= set(repaired): raise ValueError('PDBFixer lost observed heavy atoms')
        disp = max(float(np.linalg.norm(np.array(v['xyz'])-repaired[k]['xyz'])) for k, v in original.items())
        if disp > 0.001: raise ValueError(f'Observed atoms moved {disp} A')
        res.update(observed_heavy_atoms=len(original), added_heavy_atoms=len(repaired)-len(original), pdbfixer_missing_atoms=added)

        stage = 'receptor_typing'
        from b_ccd_receptor import prepare as ccd_prepare
        rigid, ccd_audit = ccd_prepare(fixed, set(), folder.parent.parent/'ccd_cache')
        (folder/'receptor.pdbqt').write_text(rigid, encoding='utf-8')
        rec = [[float(l[s:s+8]) for s in (30,38,46)] for l in rigid.splitlines() if l.startswith(('ATOM  ','HETATM')) and l[77:].strip() not in ('H','HD','HS')]
        d, ix = cKDTree(rec).query(np.array([v['xyz'] for v in repaired.values()]))
        if len(rec) != len(repaired) or len(set(ix)) != len(repaired) or d.max() > 0.001:
            raise ValueError(f'Receptor heavy atom coverage changed ({len(rec)} vs {len(repaired)}, max {float(d.max()):.4f} A)')
        res['ccd_sources'] = sorted({(a['name'], a['source']) for a in ccd_audit['residues']}) if isinstance(ccd_audit, dict) and 'residues' in ccd_audit else None

        stage = 'engine_parsers'
        for label, cls in (('lipdock_0.2.1', Receptor), ('lipdock_0.2.1-m1', GenericMetalReceptor)):
            try: cls.from_pdbqt(folder/'receptor.pdbqt'); res[label] = dict(accepted=True)
            except Exception as e: res[label] = dict(accepted=False, reason=f'{type(e).__name__}: {e}')
        lo = ref_xyz.min(axis=0)-PADDING_A; hi = ref_xyz.max(axis=0)+PADDING_A
        res['box'] = dict(center_A=((lo+hi)/2).tolist(), size_A=(hi-lo).tolist())
        ok021 = res['lipdock_0.2.1']['accepted']; okm1 = res['lipdock_0.2.1-m1']['accepted']
        res['status'] = 'prepared_0.2.1' if ok021 else ('prepared_m1_only' if okm1 else 'engine_rejected')
        stage = 'done'
    except Exception as e:
        res.update(reason=f'{type(e).__name__}: {e}', trace=traceback.format_exc(limit=3))
    res.update(stage=stage, seconds=round(time.perf_counter()-t0, 2))
    return res


def prepare(study):
    study = Path(study); p = read(study/'protocol.json')
    assert p['tool_sha256'] == sha(__file__), 'Arac protokolden sonra degisti'
    assert sha(ZIP) == ZIP_SHA
    assert not (study/'cases.json').exists(), 'Ustune yazma yok'
    import subprocess, os
    rows = []; env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for i, ident in enumerate(p['selection']['ids'], 1):
        out = study/'cases'/ident/'result.json'; t0 = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, '-B', __file__, 'one', '--study', str(study), '--id', ident],
                                  env=env, capture_output=True, text=True, timeout=CASE_TIMEOUT_S)
            (study/'logs').mkdir(exist_ok=True); (study/'logs'/f'{ident}.log').write_text(proc.stdout+proc.stderr, encoding='utf-8')
            r = read(out) if out.exists() else dict(id=ident, status='failed', stage='process', reason=f'child exit {proc.returncode}, no result')
        except subprocess.TimeoutExpired:
            r = dict(id=ident, status='failed', stage='process', reason=f'timeout {CASE_TIMEOUT_S} s')
        r['wall_seconds'] = round(time.perf_counter()-t0, 1); rows.append(r)
        write(study/'cases.partial.json', rows)
        print(f'{i}/{len(p["selection"]["ids"])} {ident} {r["status"]} {r.get("stage")} {r.get("reason","")[:90]}', flush=True)
    write(study/'cases.json', rows); (study/'cases.partial.json').unlink()
    from collections import Counter
    summary = dict(n=len(rows), status=dict(Counter(r['status'] for r in rows)),
                   failed_stage=dict(Counter(r['stage'] for r in rows if r['status'] == 'failed')),
                   environment=environment(), finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    write(study/'summary.json', summary); print(json.dumps(summary, indent=1))


def amend(study):
    """Re-run only cases that failed at stage 'process' (tool bug, not science); original rows are preserved inside each amended row."""
    import subprocess, os, shutil
    from collections import Counter
    study = Path(study)
    pre = study/'cases.pre_amend.json'
    if not pre.exists(): shutil.copy(study/'cases.json', pre)
    rows = read(pre)  # always amend from the untouched first-run rows
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for i, r in enumerate(rows):
        if not (r['status'] == 'failed' and r.get('stage') == 'process'): continue
        ident = r['id']; out = study/'cases'/ident/'result.json'; t0 = time.perf_counter()
        old_dir = study/'cases'/ident
        if old_dir.exists():  # keep earlier attempt as evidence, never overwrite
            k = 1
            while (study/'cases'/f'{ident}.attempt{k}').exists(): k += 1
            old_dir.rename(study/'cases'/f'{ident}.attempt{k}')
        proc = subprocess.run([sys.executable, '-B', __file__, 'one', '--study', str(study), '--id', ident],
                              env=env, capture_output=True, text=True, timeout=CASE_TIMEOUT_S)
        (study/'logs'/f'{ident}.amend.log').write_text(proc.stdout+proc.stderr, encoding='utf-8')
        n = read(out) if out.exists() else dict(id=ident, status='failed', stage='process', reason=f'child exit {proc.returncode}, no result')
        n['wall_seconds'] = round(time.perf_counter()-t0, 1)
        n['amended'] = dict(reason='JSON inf in component distance (component without heavy atoms); tool fixed to store null', original_row=r)
        rows[i] = n; print(ident, n['status'], n.get('stage'), n.get('reason', '')[:80], flush=True)
    write(study/'cases.json', rows)
    sm = read(study/'summary.json')
    sm['status'] = dict(Counter(r['status'] for r in rows)); sm['failed_stage'] = dict(Counter(r['stage'] for r in rows if r['status'] == 'failed'))
    sm['amended_utc'] = dt.datetime.now(dt.timezone.utc).isoformat(); write(study/'summary.json', sm); print(json.dumps(sm['status']))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest='cmd', required=True)
    pp = s.add_parser('protocol'); pp.add_argument('--out', default=str(ROOT/'artifacts/posebusters')); pp.add_argument('--all', action='store_true')
    s.add_parser('prepare').add_argument('--study', required=True)
    s.add_parser('amend').add_argument('--study', required=True)
    o = s.add_parser('one'); o.add_argument('--study', required=True); o.add_argument('--id', required=True)
    x = a.parse_args()
    if x.cmd == 'protocol': protocol(x.out, x.all)
    elif x.cmd == 'prepare': prepare(x.study)
    elif x.cmd == 'amend': amend(x.study)
    else:
        st = Path(x.study); assert x.id in read(st/'protocol.json')['selection']['ids']
        r = prepare_case(zipfile.ZipFile(ZIP), x.id, st/'cases'/x.id)
        write(st/'cases'/x.id/'result.json', r)
