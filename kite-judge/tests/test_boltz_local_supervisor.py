"""Synthetic supervisor filesystem, process table and dual clock tests."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

import pytest
from bench_f import boltz_local_supervisor as S


def stamp(hm,day='2026-10-12'):
    return datetime.fromisoformat(day+'T'+hm+':00+03:00').timestamp()


def fixture(tmp_path,alive=True):
    repo=tmp_path/'repo';runner=repo/'artifacts/20261009T072219Z_runner'
    (runner/'queue').mkdir(parents=True);(runner/'done').mkdir()
    (runner/'runner.pid').write_text('123')
    starter=tmp_path/'start.sh';starter.write_text('# KITE-JOB\nexit 0\n')
    control=tmp_path/'study/control';out=tmp_path/'output';out.mkdir()
    obj=S.Supervisor(repo,out,control,starter,process_table=lambda:[],pid_alive=lambda pid:alive)
    return obj,runner


@pytest.mark.parametrize('hm,paused',[('06:14',False),('06:15',True),('08:14',True),('08:15',False),('14:15',True),('17:00',False)])
def test_window_boundaries(tmp_path,hm,paused):
    obj,runner=fixture(tmp_path)
    result=obj.tick(stamp(hm),10)
    assert (result=='UYUTABILIRSIN')==paused
    assert (obj.control/'durak.hold').exists()==paused


@pytest.mark.parametrize('day',['2026-10-17','2026-10-18'])
def test_weekend_not_paused(tmp_path,day):
    obj,_=fixture(tmp_path)
    assert obj.tick(stamp('06:30',day),10)=='START_QUEUED'


def test_skip_day_disables_both_windows(tmp_path):
    obj,runner=fixture(tmp_path)
    (obj.control/'skip_2026-10-12').touch()
    assert obj.tick(stamp('06:30'),10)=='START_QUEUED'
    assert obj.tick(stamp('14:30'),20)=='WAIT_RUNNER'
    assert not (obj.control/'durak.hold').exists()


def test_pause_file_persists_without_wake_and_release_on_removal(tmp_path):
    obj,runner=fixture(tmp_path)
    pause=obj.control/'pause';pause.touch()
    assert obj.tick(stamp('18:00'),10)=='UYUTABILIRSIN'
    assert obj.tick(stamp('18:01'),70)=='UYUTABILIRSIN'
    assert len(list((runner/'queue').glob('*.sh')))==1
    pause.unlink()
    assert obj.tick(stamp('18:02'),130)=='WAIT_RUNNER'
    assert not (obj.control/'durak.hold').exists()


def test_pause_file_released_on_wake_but_new_pause_not_ignored(tmp_path):
    obj,runner=fixture(tmp_path)
    wall=stamp('18:00');pause=obj.control/'pause';pause.touch();os.utime(pause,(wall-1,wall-1))
    obj.tick(wall,10)
    assert obj.tick(wall+400,70)=='WAIT_RUNNER'
    assert not obj.state['paused'] and not (obj.control/'durak.hold').exists()
    pause.unlink();pause.touch();os.utime(pause,(wall+401,wall+401))
    assert obj.tick(wall+460,130)=='UYUTABILIRSIN'


@pytest.mark.parametrize('excess,wake',[(300,False),(301,True)])
def test_wake_threshold_and_clock_log(tmp_path,excess,wake):
    obj,_=fixture(tmp_path)
    wall=stamp('18:00');obj.tick(wall,10);obj.tick(wall+60+excess,70)
    assert obj.state['wake_detected'] is wake
    assert len((obj.study/'clock_log.tsv').read_text().splitlines())==3


@pytest.mark.parametrize('wake',[False,True])
def test_durak_holds_and_releases_actual_synthetic_job(tmp_path,wake):
    obj,runner=fixture(tmp_path)
    wall=stamp('06:15')
    assert obj.tick(wall,10,[dict(pid=88,argv=['python','instrument_boltz.py','metrics','predict'])])=='DRAINING'
    queued=next((runner/'queue').glob('*.sh'))
    current=queued.stem
    (runner/'current').write_text(current)
    process=subprocess.Popen(['bash',str(queued)])
    try:
        assert process.poll() is None
        # No duplicate durak queued while the job is current.
        obj.tick(wall+60,70)
        assert len(list((runner/'queue').glob('*.sh')))==1
        when,mono=(wall+500,130) if wake else (stamp('08:15'),7210)
        obj.tick(when,mono)
        assert not (obj.control/'durak.hold').exists()
        assert process.wait(timeout=5)==0
    finally:
        if process.poll() is None:
            process.terminate();process.wait(timeout=5)


@pytest.mark.parametrize('error',['E_GPU_UNHEALTHY','E_CHUNK_PERSISTENT_FAILURE','E_GPU_BUSY','E_OTHER','E_PREFLIGHT_REQUIRED','E_CHUNK_NO_OUTPUT'])
def test_fatal_errors_stop_without_relaunch(tmp_path,error):
    obj,runner=fixture(tmp_path)
    log=obj.output/'launches/a/worker.log';log.parent.mkdir(parents=True);log.write_text(error+'\n')
    assert obj.tick(stamp('18:00'),10)=='STOPPED'
    assert obj.state['reason']==error and not list((runner/'queue').iterdir())


@pytest.mark.parametrize('error',['E_CPU_BUSY','E_INFRA_INTERRUPTED'])
def test_retryable_errors_wait_120_seconds(tmp_path,error):
    obj,runner=fixture(tmp_path)
    wall=stamp('18:00');log=obj.output/'launches/a/worker.log';log.parent.mkdir(parents=True);log.write_text(error+'\n')
    os.utime(log,(wall,wall))
    assert obj.tick(wall+119,10)=='WAIT_RELAUNCH'
    assert obj.tick(wall+120,11)=='START_QUEUED'
    assert len(list((runner/'queue').glob('*.sh')))==1


def test_five_relaunches_without_progress_stop(tmp_path):
    obj,runner=fixture(tmp_path)
    wall=stamp('18:00');log=obj.output/'launches/a/worker.log';log.parent.mkdir(parents=True);log.write_text('E_INFRA_INTERRUPTED\n')
    os.utime(log,(wall-200,wall-200))
    for i in range(5):
        assert obj.tick(wall+120*i,10+120*i)=='START_QUEUED'
        for p in (runner/'queue').iterdir():p.unlink()
    assert obj.tick(wall+600,610)=='STOPPED'
    assert obj.state['reason']=='E_RELAUNCH_NO_PROGRESS'


@pytest.mark.parametrize('progress',['seal','finished'])
def test_new_progress_resets_relaunch_counter(tmp_path,progress):
    obj,runner=fixture(tmp_path)
    obj.state['consecutive_relaunches']=4
    if progress=='seal':
        p=obj.output/'seals/FAKE/1.json';p.parent.mkdir(parents=True);p.write_text('{"gpu_class":"LOCAL","status":"FAILED"}')
    else:
        p=obj.output/'chunks/a/attempt_0000/finished.json';p.parent.mkdir(parents=True);p.write_text('{}')
    obj.tick(stamp('18:00'),10)
    assert obj.state['consecutive_relaunches']==0


def test_runner_dead_and_done(tmp_path,monkeypatch):
    obj,runner=fixture(tmp_path,alive=False)
    assert obj.tick(stamp('18:00'),10)=='STOPPED' and obj.state['reason']=='RUNNER_DEAD'
    # A complete run does not require a surviving runner.
    other=tmp_path/'done';other.mkdir();obj,_=fixture(other,alive=False)
    monkeypatch.setattr(obj,'counts',lambda:(2409,123,{'OK':2409}))
    assert obj.tick(stamp('18:00'),10)=='DONE'
    assert json.loads((obj.study/'supervisor_state.json').read_text())['state']=='DONE'


def test_process_roles_ignore_watch_and_supervisor():
    rows=[dict(pid=1,argv=['python','boltz_local_supervisor.py','--start-job','start']),
          dict(pid=2,argv=['watch','pgrep -f "[b]oltz_runtime.py run"']),
          dict(pid=3,argv=['pgrep','-f','boltz_runtime.py run']),
          dict(pid=4,argv=['python','/bundle/boltz_runtime.py','run']),
          dict(pid=5,argv=['python','instrument_boltz.py','metrics','predict']),
          dict(pid=6,argv=['boltz','predict','fake'])]
    assert S.roles(rows)==dict(worker=[4],predict=[5,6])


def test_control_stop_releases_hold(tmp_path):
    obj,_=fixture(tmp_path);obj.tick(stamp('06:30'),10)
    (obj.control/'stop').touch()
    assert obj.tick(stamp('06:31'),70)=='STOPPED'
    assert obj.state['reason']=='CONTROL_STOP' and not (obj.control/'durak.hold').exists()
