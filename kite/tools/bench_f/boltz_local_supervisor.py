"""Record 19 LOCAL supervisor. Standard library only; never inspect predictions.

Construction and tick are injectable for synthetic tests. The CLI is for later
user-authorized execution; it is not started by the package preparation task.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import uuid
from zoneinfo import ZoneInfo

ZONE=ZoneInfo('Europe/Istanbul')
INTERVAL=60
WAKE_THRESHOLD=300
COOLDOWN=120
LOCAL_SEALS=2409


def atomic(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp.'+uuid.uuid4().hex)
    with temporary.open('x',encoding='utf-8') as handle:
        handle.write(text);handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)


def alive(pid):
    try:
        os.kill(int(pid),0)
        stat=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return stat[0]!='Z'
    except (OSError,ValueError):
        return False


def processes():
    """pgrep patterns exclude the probe itself; argv checks exclude watch."""
    pids=set()
    for pattern in ('[b]oltz_runtime.py run','[b]oltz predict','[i]nstrument_boltz.py.*predict','[b]oltz.main.*predict'):
        result=subprocess.run(['pgrep','-f',pattern],capture_output=True,text=True)
        if result.returncode not in (0,1):
            raise RuntimeError('E_PROCESS_TABLE')
        pids.update(int(s) for s in result.stdout.split())
    result=[]
    for pid in sorted(pids):
        try:
            argv=(Path('/proc')/str(pid)/'cmdline').read_bytes().decode().split('\x00')
            result.append(dict(pid=pid,argv=[s for s in argv if s]))
        except (OSError,UnicodeError):
            continue
    return result


def roles(table):
    worker,predict=[],[]
    for process in table:
        argv=process['argv']
        if not argv or Path(argv[0]).name in ('watch','pgrep','grep','bash','sh'):
            continue
        names=[Path(a).name for a in argv]
        if any(name=='boltz_runtime.py' and i+1<len(argv) and argv[i+1]=='run' for i,name in enumerate(names)):
            worker.append(process['pid'])
        if ('predict' in argv and ('instrument_boltz.py' in names or 'boltz' in names or 'boltz.main' in argv)):
            predict.append(process['pid'])
    return dict(worker=worker,predict=predict)


def window(wall):
    local=datetime.fromtimestamp(wall,ZONE)
    if local.weekday()>=5:
        return None
    minutes=local.hour*60+local.minute
    for start,end in ((375,495),(855,1020)):
        if start<=minutes<end:
            return local.date().isoformat()+f':{start}-{end}'
    return None


class Supervisor:
    def __init__(self,repo,output,control,start_job,*,study=None,process_table=None,pid_alive=None):
        self.repo,self.output,self.control,self.start_job=map(Path,(repo,output,control,start_job))
        self.study=Path(study) if study else self.control.parent
        self.runner=self.repo/'artifacts/20261009T072219Z_runner'
        self.process_table=process_table or processes;self.pid_alive=pid_alive or alive
        self.control.mkdir(parents=True,exist_ok=True);self.study.mkdir(parents=True,exist_ok=True)
        state_path=self.study/'supervisor_state.json'
        self.state=json.loads(state_path.read_text()) if state_path.exists() else dict(
            state='STARTING',consecutive_relaunches=0,launches=0,progress=[0,0],paused=False,
            durak_name='000_boltz_durak_'+uuid.uuid4().hex,has_started=False)
        if not self.start_job.is_file() or self.start_job.read_text().splitlines()[0]!='# KITE-JOB':
            raise RuntimeError('E_START_JOB')

    def release(self):
        hold=self.control/'durak.hold'
        if hold.exists():
            hold.unlink()

    def counts(self):
        local=0;statuses={}
        for path in (self.output/'seals').glob('*/*.json'):
            record=json.loads(path.read_text())
            if record.get('gpu_class')=='LOCAL':
                local+=1
                status=record.get('status','UNKNOWN');statuses[status]=statuses.get(status,0)+1
        return local,len(list((self.output/'chunks').glob('*/attempt_*/finished.json'))),statuses

    def publish(self,state,reason='',**fields):
        self.state.update(state=state,reason=reason,**fields)
        atomic(self.study/'supervisor_state.json',json.dumps(self.state,indent=2)+'\n')
        text=f"{self.state.get('local_time','')} {state} {reason}\n"
        text+=f"LOCAL seals {self.state.get('seals',0)}/{LOCAL_SEALS}; finished {self.state.get('finished',0)}; worker {self.state.get('worker',[])}; predict {self.state.get('predict',[])}\n"
        atomic(self.study/'status.txt',text)
        return state

    def latest_error(self):
        logs=list((self.output/'launches').glob('*/worker.log'))
        if not logs:
            return '',None,False
        path=max(logs,key=lambda p:p.stat().st_mtime)
        lines=path.read_text(errors='replace').splitlines()
        last=lines[-1].strip() if lines else ''
        match=re.search(r'\bE_[A-Z0-9_]+',last)
        if match:
            return match.group(0),path.stat().st_mtime,True
        if last:
            try:
                normal=json.loads(last).get('status')=='RUNNER_RETURNED'
            except (ValueError,AttributeError):
                normal=False
            if not normal:
                return last,path.stat().st_mtime,True
        return '',path.stat().st_mtime,True

    def durak(self,current):
        name=self.state['durak_name']
        queued=self.runner/'queue'/(name+'.sh')
        # Do not queue duplicate durak jobs while the first is current or queued.
        if queued.exists() or current==name:
            return
        hold=self.control/'durak.hold'
        script='# KITE-JOB\nset -eu\nwhile [ -f '+shlex.quote(str(hold))+' ]; do sleep 3; done\nexit 0\n'
        with queued.open('x') as handle:
            handle.write(script)

    def tick(self,wall,mono,table=None):
        previous_wall=self.state.get('wall');previous_mono=self.state.get('mono')
        wall_gap=wall-previous_wall if previous_wall is not None else 0
        mono_gap=mono-previous_mono if previous_mono is not None else 0
        wake=wall_gap-mono_gap>WAKE_THRESHOLD
        with (self.study/'clock_log.tsv').open('a') as log:
            if log.tell()==0:
                log.write('wall\tmono\twall_gap\tmono_gap\twake\n')
            log.write(f'{wall}\t{mono}\t{wall_gap}\t{mono_gap}\t{str(wake).lower()}\n')
        p=roles(self.process_table() if table is None else table)
        n,finished,statuses=self.counts()
        if [n,finished]!=self.state['progress']:
            self.state['consecutive_relaunches']=0
        self.state.update(wall=wall,mono=mono,wall_gap=wall_gap,mono_gap=mono_gap,wake_detected=wake,
            local_time=datetime.fromtimestamp(wall,ZONE).isoformat(),seals=n,finished=finished,status_counts=statuses,
            worker=p['worker'],predict=p['predict'],progress=[n,finished])
        if self.state['state'] in ('STOPPED','DONE'):
            self.release();return self.publish(self.state['state'],self.state.get('reason',''))
        if (self.control/'stop').exists():
            self.release();return self.publish('STOPPED','CONTROL_STOP')
        if n==LOCAL_SEALS:
            self.release();return self.publish('DONE')
        if n>LOCAL_SEALS:
            self.release();return self.publish('STOPPED','E_EXTRA_LOCAL_SEALS')
        pid_file=self.runner/'runner.pid'
        if not pid_file.exists() or not self.pid_alive(pid_file.read_text().strip()):
            self.release();return self.publish('STOPPED','RUNNER_DEAD')
        token=window(wall)
        day=datetime.fromtimestamp(wall,ZONE).date().isoformat()
        if (self.control/('skip_'+day)).exists():
            token=None
        pause=self.control/'pause'
        signature=pause.stat().st_mtime_ns if pause.exists() else None
        if signature is None:
            self.state.pop('ignored_pause_signature',None)
        if wake:
            if token and self.state.get('paused'):
                self.state['released_window']=token
            # A file older than all possible post-wake active time definitely
            # predates this wake, even if created between the previous ticks.
            if signature is not None and pause.stat().st_mtime<=wall-mono_gap:
                self.state['ignored_pause_signature']=signature
        pause_active=signature is not None and signature!=self.state.get('ignored_pause_signature')
        window_active=token is not None and token!=self.state.get('released_window')
        if token is None:
            self.state.pop('released_window',None)
        is_paused=pause_active or window_active
        self.state['paused']=is_paused
        current_path=self.runner/'current'
        current=current_path.read_text().strip() if current_path.exists() else ''
        queue=self.runner/'queue'
        if not queue.is_dir():
            return self.publish('STOPPED','E_RUNNER_QUEUE_MISSING')
        if is_paused:
            atomic(self.control/'durak.hold','hold\n')
            self.durak(current)
            return self.publish('DRAINING' if p['predict'] else 'UYUTABILIRSIN')
        self.release()
        if p['worker']:
            self.state['has_started']=True
            return self.publish('RUNNING')
        error,error_time,has_log=self.latest_error()
        if error and error not in ('E_CPU_BUSY','E_INFRA_INTERRUPTED'):
            return self.publish('STOPPED',error)
        if self.state['consecutive_relaunches']>=5:
            return self.publish('STOPPED','E_RELAUNCH_NO_PROGRESS')
        if current or any(queue.iterdir()):
            return self.publish('WAIT_RUNNER')
        if error and wall-max(error_time or 0,self.state.get('last_launch_wall',0))<COOLDOWN:
            return self.publish('WAIT_RELAUNCH',error)
        if self.state.get('last_launch_wall') is not None and wall-self.state['last_launch_wall']<COOLDOWN:
            return self.publish('WAIT_RELAUNCH',error)
        name='boltz_local_start_'+str(int(wall))+'_'+uuid.uuid4().hex+'.sh'
        with (queue/name).open('x') as out:
            out.write(self.start_job.read_text())
        if self.state['has_started'] or has_log:
            self.state['consecutive_relaunches']+=1
        self.state.update(has_started=True,last_launch_wall=wall,launches=self.state['launches']+1)
        return self.publish('START_QUEUED')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','output','control','start-job'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--study',type=Path)
    args=parser.parse_args(argv)
    supervisor=Supervisor(args.repo,args.output,args.control,args.start_job,study=args.study)
    while True:
        state=supervisor.tick(time.time(),time.monotonic())
        if state in ('STOPPED','DONE'):
            return 0 if state=='DONE' or supervisor.state['reason']=='CONTROL_STOP' else 1
        time.sleep(INTERVAL)


if __name__=='__main__':
    raise SystemExit(main())
