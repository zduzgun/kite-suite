"""Addendum 5 synthetic fixtures; never run a molecular engine or access a service."""
import hashlib
import json
from pathlib import Path
import pytest
from bench_f import f2_arms as f


def two_pose(path):
    block = 'fixture\n  synthetic\n\n  1  0  0  0  0  0            999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n'
    path.write_text(block*2)
    return path


def test_pool_scores_map_sdf_order_without_selection(tmp_path):
    sdf = two_pose(tmp_path/'synthetic.sdf')
    log = 'Affinity: -7.0 (kcal/mol)\nCNNscore: 0.7\nCNNaffinity: 6.4\nAffinity: -8\nCNNscore: 0.7\nCNNaffinity: 7.1\n'
    rows = f.rescore_rows(log, [1,0], f.sdf_count(sdf))
    f.write_rescore(tmp_path/'pool_rescore.tsv', rows)
    assert [r['pool_index'] for r in rows] == [1,0]
    assert [r['vina_affinity'] for r in rows] == [-7,-8]
    assert (tmp_path/'pool_rescore.tsv').read_text().splitlines()[0] == 'pool_index\tCNNscore\tCNNaffinity\tvina_affinity'


@pytest.mark.parametrize('order', ([0,0], [0], [0,2], [False,1]))
def test_pool_order_invalid(order):
    with pytest.raises(RuntimeError, match='E_POOL_ORDER'):
        f.rescore_rows('', order, 2)


@pytest.mark.parametrize('text', ('Affinity: -1\nCNNscore: 0.2\n',
    'CNNscore: 0.3\n', 'Affinity: -1\nCNNscore: 0.2\nCNNscore: 0.3\nCNNaffinity: 4\n'))
def test_pool_missing_or_duplicate_scores_fail(text):
    with pytest.raises(RuntimeError):
        f.rescore_rows(text, [0], 1)


def test_gnina_settings_and_pool_command(tmp_path, monkeypatch):
    monkeypatch.setenv('GNINA_IMAGE', '/images/frozen.sif')
    monkeypatch.setenv('KITE_RESULTS', '/kite/results')
    f.write(tmp_path/'box.json', dict(center_A=[1,2,3], size_A=[10,11,12]))
    cmd = f.gnina_command(tmp_path, f.SEEDS[0], tmp_path/'result')
    assert cmd[cmd.index('--exhaustiveness')+1] == '8'
    assert cmd[cmd.index('--num_modes')+1] == '9'
    assert cmd[cmd.index('--center_z')+1] == '3'
    assert '--autobox_ligand' not in cmd and '--cnn_scoring' not in cmd
    assert '--no_gpu' in cmd and cmd[cmd.index('--cpu')+1] == '1'
    cmd = f.gnina_command(tmp_path, 1, tmp_path, tmp_path/'ranked_poses.sdf')
    assert cmd[-4:] == ['--score_only', '--cpu', '1', '--no_gpu']
    assert '--seed' not in cmd and '--center_x' not in cmd


def test_input_whitelist_copy_and_hash(tmp_path):
    source = tmp_path/'src'; source.mkdir()
    for n in f.GNINA_FILES:
        (source/n).write_bytes(b'fixture')
    (source/'crystal_ligand.sdf').write_bytes(b'forbidden')
    dest = tmp_path/'dst'
    hashes = f.copy_inputs(source, dest, f.GNINA_FILES)
    assert set(p.name for p in dest.iterdir()) == set(f.GNINA_FILES)
    f.verify_files(dest, hashes)
    (dest/'query.sdf').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='E_HASH'):
        f.verify_files(dest, hashes)


def test_failed_seal_resumes_and_rejects_changed_or_extra_files(tmp_path):
    dest = tmp_path/'results/ABCD/1'; dest.mkdir(parents=True)
    (dest/'gnina.log').write_text('failed fixture')
    inputs = {'input':'a'}
    outputs = {'results/ABCD/1/gnina.log':f.sha(dest/'gnina.log')}
    f.write(tmp_path/'seals/ABCD/1.json', dict(status='FAILED', inputs=inputs, outputs=outputs))
    assert f.resume(tmp_path, 'ABCD', 1, inputs)['status'] == 'FAILED'
    with pytest.raises(RuntimeError, match='E_RESUME_INPUT_CHANGED'):
        f.resume(tmp_path, 'ABCD', 1, {'input':'b'})
    (dest/'extra').write_text('extra')
    with pytest.raises(RuntimeError, match='E_RESUME_OUTPUT_SET'):
        f.resume(tmp_path, 'ABCD', 1, inputs)


def test_unsealed_result_is_preserved(tmp_path):
    (tmp_path/'out/ABCD/1').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='E_UNSEALED_RESULT'):
        f.resume(tmp_path, 'ABCD', 1, {})


def test_boltz_yaml_only_sequence_smiles_and_msa():
    text = f.boltz_yaml({'AA':'ACDE', 'B':'ACDE'}, 'C[C@H](O)C(=O)O')
    assert text.count('msa: msas/'+hashlib.sha1(b'ACDE').hexdigest()+'.a3m') == 2
    assert '"AA"' in text and '"C[C@H](O)C(=O)O"' in text
    for forbidden in ('template', 'constraint', 'pocket', 'contact', 'coordinates'):
        assert forbidden not in text


def test_msa_own_client_mock_and_reuse(tmp_path):
    seq = 'ACDE'; ident = hashlib.sha1(seq.encode()).hexdigest()
    (tmp_path/'sequences_unique.fasta').write_text(f'>{ident}\n{seq}\n')
    calls = []
    def client(seqs, prefix, **kwargs):
        calls.append((seqs, kwargs))
        return ['>101\nACDE\n>102\nAC-E\n']
    assert f.fetch_msas(tmp_path, client) == 1
    assert f.fetch_msas(tmp_path, client) == 1
    assert calls == [([seq], dict(use_env=True, use_pairing=False))]
    (tmp_path/'msas'/f'{ident}.a3m').write_text('tampered')
    with pytest.raises(RuntimeError, match='E_HASH'):
        f.fetch_msas(tmp_path, client)


def test_msa_wrong_query_is_rejected(tmp_path):
    ident = hashlib.sha1(b'ACDE').hexdigest()
    (tmp_path/'sequences_unique.fasta').write_text(f'>{ident}\nACDE\n')
    with pytest.raises(RuntimeError, match='E_MSA_QUERY'):
        f.fetch_msas(tmp_path, lambda *a,**k: ['>101\nAAAA\n'])
    assert not (tmp_path/'msas'/f'{ident}.a3m').exists()


def test_contiguous_gpu_blocks_cover_all_cases():
    blocks = f.contiguous_blocks(1396,8)
    assert blocks[0][0] == 0 and blocks[-1][1] == 1396
    assert [hi for lo,hi in blocks[:-1]] == [lo for lo,hi in blocks[1:]]
    assert sorted(hi-lo for lo,hi in blocks) == [174]*4+[175]*4


def test_slurm_qos_and_names_only_template():
    text = f.slurm('gnina','barbun')
    assert '--array=0-39' in text and '--ntasks=40' in text
    assert '--array=0-4' in f.slurm('gnina','barbun', True)
    assert '--array=0\n' in f.slurm('pool','debug')
    assert '--gres=gpu:1' in f.slurm('boltz','barbun-cuda')
    assert '--cpus-per-task=20' in f.slurm('boltz','barbun-cuda')
    for mode in ('gnina','pool'):
        template = f.submit_template(mode)
        assert 'FREE=$((40 - USED))' in template
        assert '"$E1" -gt 99' in template and 'NEXT-100' in template
        assert 'KITE_IMAGE' not in template and 'run_kite' not in template


@pytest.mark.parametrize('name', ('crystal_ligand.sdf','reference_ligand.sdf','box_ligand.sdf','ligand_input.sdf','protein.pdb','selected.pdb','repaired.pdb'))
def test_forbidden_bundle_files_fail(tmp_path, name):
    (tmp_path/name).write_text('fixture')
    with pytest.raises(RuntimeError):
        f.check_whitelist(tmp_path, 'gnina')


def test_boltz_command_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv('BOLTZ','/env/bin/boltz')
    monkeypatch.setenv('BOLTZ_CACHE','/weights')
    assert f.boltz_command(tmp_path,'ABCD',20261201) == ['/env/bin/boltz','predict',
        str(tmp_path/'cases/ABCD.yaml'), '--cache','/weights','--out_dir',
        str(tmp_path/'out/ABCD/20261201'), '--seed','20261201']


def fake_bundle(tmp_path, mode):
    ident, seed = 'ABCD', f.SEEDS[0]
    (tmp_path/'cases'/ident).mkdir(parents=True)
    (tmp_path/'cases'/ident/'receptor.pdbqt').write_text('fixture')
    (tmp_path/'cases'/ident/'query.sdf').write_text('fixture')
    f.write(tmp_path/'cases'/ident/'box.json', dict(center_A=[0,0,0],size_A=[10,10,10]))
    (tmp_path/'run_task.py').write_text('fixture')
    (tmp_path/'tasks.tsv').write_text(f'{ident}\t{seed}\n')
    f.write(tmp_path/'protocol.json', {})
    f.manifest(tmp_path)
    return ident, seed


def test_gnina_worker_seals_and_does_not_run_again(tmp_path, monkeypatch):
    ident,seed = fake_bundle(tmp_path,'gnina')
    monkeypatch.setenv('GNINA_IMAGE','fixture.sif')
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        Path(cmd[cmd.index('-o')+1]).write_text('synthetic output')
        Path(cmd[cmd.index('--log')+1]).write_text('synthetic log')
        return type('Completed', (), {'returncode':0})()
    monkeypatch.setattr(f.subprocess,'run',run)
    assert f.task(tmp_path,'gnina',ident,seed)
    assert f.task(tmp_path,'gnina',ident,seed)
    assert len(calls) == 1
    record = f.read(tmp_path/'seals'/ident/(str(seed)+'.json'))
    assert len(record['outputs']) == 2
    assert record['status'] == 'OK'


def test_oom_failure_stays_sealed(tmp_path, monkeypatch):
    ident,seed = fake_bundle(tmp_path,'gnina')
    monkeypatch.setenv('GNINA_IMAGE','fixture.sif')
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        kwargs['stdout'].write(b'CUDA out of memory')
        return type('Completed', (), {'returncode':137})()
    monkeypatch.setattr(f.subprocess,'run',run)
    assert not f.task(tmp_path,'gnina',ident,seed)
    assert not f.task(tmp_path,'gnina',ident,seed)
    assert len(calls) == 1
    record = f.read(tmp_path/'seals'/ident/(str(seed)+'.json'))
    assert record['error'] == 'E_OOM' and record['status'] == 'FAILED'
    assert (tmp_path/'status'/f'{ident}_{seed}.tsv').read_text().split('\t')[2] == 'FAILED'


def test_boltz_worker_copies_rank0_only(tmp_path, monkeypatch):
    ident,seed = 'ABCD', f.SEEDS[0]
    seq, h = 'ACDE', hashlib.sha1(b'ACDE').hexdigest()
    (tmp_path/'cases').mkdir()
    (tmp_path/'cases'/f'{ident}.yaml').write_text(f.boltz_yaml({'A':seq},'CCO'))
    f.write(tmp_path/'chain_sequences.json',{ident:{'A':seq}})
    (tmp_path/'tasks.tsv').write_text(f'{ident}\t{seed}\n')
    (tmp_path/'run_task.py').write_text('fixture'); f.write(tmp_path/'protocol.json',{})
    f.manifest(tmp_path)
    (tmp_path/'msas').mkdir()
    msa = tmp_path/'msas'/f'{h}.a3m'; msa.write_text('>101\nACDE\n')
    f.write(tmp_path/'msas'/f'{h}.seal.json',{'files':{msa.name:f.sha(msa)}})
    monkeypatch.setenv('BOLTZ','fixture'); monkeypatch.setenv('BOLTZ_CACHE','weights')
    def run(cmd, **kwargs):
        p = Path(cmd[cmd.index('--out_dir')+1])/('boltz_results_'+ident)/'predictions'/ident; p.mkdir(parents=True)
        for n in (f'{ident}_model_0.cif',f'confidence_{ident}_model_0.json',f'{ident}_model_1.cif'):
            (p/n).write_text('synthetic rank fixture')
        return type('Completed', (), {'returncode':0})()
    monkeypatch.setattr(f.subprocess,'run',run)
    assert f.task(tmp_path,'boltz',ident,seed)
    assert sorted(p.name for p in (tmp_path/'results'/ident/str(seed)).iterdir()) == [f'{ident}_model_0.cif',f'confidence_{ident}_model_0.json']
