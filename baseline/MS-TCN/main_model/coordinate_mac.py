"""Use the existing, host-key-verified Mac tunnel to run and collect the assigned jobs."""
import hashlib
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from worker import DATA, MAC_JOBS, REST, check

RUN = Path(__file__).resolve().parent
IDENTITY = Path('/home/arjun/.ssh/zahra_mac')
HOST = 'zahrakavian@127.0.0.1'
CONNECTION = ['ssh', '-T', '-p', '22222', '-i', str(IDENTITY), '-o', 'IdentitiesOnly=yes',
              '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'StrictHostKeyChecking=yes',
              '-o', 'HostKeyAlias=zahra-training-mac', '-o', 'ServerAliveInterval=15',
              '-o', 'ServerAliveCountMax=2']
BASE = '/Users/zahrakavian/Desktop/Workspace/Work/code/zahra-mstcn-benchmark'
OLD = BASE + '/distributed-step-2'
REMOTE = OLD + '/gss-all-exercises'
SOURCE = REMOTE + '/source'
PYTHON = BASE + '/.venv/bin/python'


def remote(command, check_status=True):
    return subprocess.run([*CONNECTION, HOST, command], text=True, capture_output=True, check=check_status)


def rsync(source, target, *flags):
    subprocess.run(['rsync', '-a', '--partial', '-e', shlex.join(CONNECTION), *flags,
                    source, target], check=True)


def signature(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare():
    remote(f'mkdir -p {SOURCE}/baseline/MS-TCN {SOURCE}/{Path(REST).parent}')
    rsync('baseline/MS-TCN/mstcn/', f'{HOST}:{SOURCE}/baseline/MS-TCN/mstcn/',
          '--exclude=__pycache__', '--exclude=figures')
    rsync(REST, f'{HOST}:{SOURCE}/{REST}')
    rsync(str(RUN / 'worker.py'), f'{HOST}:{REMOTE}/worker.py')
    remote(f'cd {SOURCE}/baseline && test -L mstcn || ln -s MS-TCN/mstcn mstcn')
    old_data = f'{OLD}/input/{DATA}'
    data = f'{SOURCE}/{DATA}'
    existing = remote(f'shasum -a 256 {old_data}/manifest.json', False)
    remote(f'mkdir -p {Path(data).parent}')
    if existing.returncode == 0 and existing.stdout.split()[0] == signature(Path(DATA) / 'manifest.json'):
        remote(f'test -e {data} || ln -s {old_data} {data}')
        print('Reusing the matching prepared wrist dataset already on the Mac.', flush=True)
    else:
        remote(f'mkdir -p {data}')
        rsync(f'{DATA}/', f'{HOST}:{data}/', '--copy-links')
        print('Staged the prepared wrist dataset on the Mac.', flush=True)
    actual = remote(f'shasum -a 256 {data}/manifest.json').stdout.split()[0]
    assert actual == signature(Path(DATA) / 'manifest.json'), 'Prepared dataset manifest differs'
    probe = 'import platform, torch; print(platform.machine(),torch.__version__,torch.backends.mps.is_available())'
    result = remote(shlex.join([PYTHON, '-B', '-c', probe])).stdout.strip()
    print(f'Mac runtime: {result}', flush=True)
    return 'mps' if result.split()[-1] == 'True' else 'cpu'


def start(device):
    worker = shlex.join([PYTHON, '-B', '-u', f'{REMOTE}/worker.py', 'queue', '--lane', 'mac',
                         '--device', device, '--parallel', '1'])
    inner = f'ulimit -Sn 8192 && cd {SOURCE} && {worker}; code=$?; printf "%s\n" "$code" > {REMOTE}/exit_code'
    program = (f'if test -s {REMOTE}/queue.pid && kill -0 "$(cat {REMOTE}/queue.pid)" 2>/dev/null; then '
               f'printf "Already running\n"; else '
               f'rm -f {REMOTE}/exit_code; nohup /bin/bash -c {shlex.quote(inner)} '
               f'>> {REMOTE}/training.log 2>&1 < /dev/null & printf "%s\n" "$!" > {REMOTE}/queue.pid; fi')
    remote(program)
    print(f'Mac queue started on {device}.', flush=True)


def retrieve():
    done = 0
    for fold, exercise in sorted(MAC_JOBS):
        parent = RUN / 'holdouts' / f'fold_{fold}'
        destination = parent / exercise
        if check(exercise, fold, destination):
            done += 1
            continue
        path = f'{REMOTE}/holdouts/fold_{fold}/{exercise}'
        state = remote(f'cat {path}.status.json', False)
        if state.returncode or not json.loads(state.stdout)['complete']:
            continue
        parent.mkdir(parents=True, exist_ok=True)
        stage = destination.with_name(f'.{exercise}.mac-transfer')
        rsync(f'{HOST}:{path}/', str(stage) + '/',
              '--include=**/data/manifest.json', '--include=**/data/mask_audit.json',
              '--exclude=**/data/*')
        assert check(exercise, fold, stage), f'Incomplete transfer for {exercise}, fold {fold}'
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
        print(f'Collected Mac result: fold {fold}, {exercise}.', flush=True)
        done += 1
    return done


def main():
    print('Waiting for the previously configured Mac SSH tunnel on loopback port 22222.', flush=True)
    device = None
    fallback = False
    connected = False
    while True:
        if remote('true', False).returncode:
            connected = False
            time.sleep(25)
            continue
        try:
            if not connected:
                print('Mac SSH connection verified.', flush=True)
                connected = True
            if device is None:
                device = prepare()
                start(device)
            if retrieve() == len(MAC_JOBS):
                print('All assigned Mac runs collected.', flush=True)
                return
            status = remote(f'cat {REMOTE}/exit_code', False)
            if status.returncode == 0 and status.stdout.strip() != '0':
                if device == 'mps' and not fallback:
                    print('Retrying the incomplete Mac jobs on CPU.', flush=True)
                    fallback = True
                    start('cpu')
                else:
                    tail = remote(f'tail -n 20 {REMOTE}/training.log')
                    raise RuntimeError(tail.stdout)
        except subprocess.CalledProcessError as exc:
            if remote('true', False).returncode:
                connected = False
            else:
                raise
        time.sleep(25)


if __name__ == '__main__':
    main()
