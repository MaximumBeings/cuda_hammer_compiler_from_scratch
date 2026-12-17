#!/usr/bin/env python3
"""Preparation only: explicit future permission and a fresh dedicated VM required."""
import argparse
import datetime
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def clock_failure(text):
    return bool(re.search(r'(failed|unable|cannot|could not|error)[^\n]*(lock|control)[^\n]*clock|failed to set.*clock', text, re.I))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--authorized-fresh-dedicated-h100-sxm-vm', action='store_true', required=True)
    ap.add_argument('--gpu-uuid', required=True)
    ap.add_argument('--smoke', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if not re.fullmatch(r'GPU-[a-fA-F0-9-]+', a.gpu_uuid):
        ap.error('Expected one GPU UUID, not an index or MIG UUID')
    smoke = a.smoke.resolve()
    if not smoke.is_file() or not os.access(smoke, os.X_OK):
        ap.error('Provide an already-built executable from smoke.cu')
    a.out.mkdir(parents=True, exist_ok=False)
    sudo = [] if os.geteuid() == 0 else ['sudo', '-n']
    locked = False
    persistence_changed = False
    logger = None
    log_file = None
    status = 1

    def run(label, argv, check=True):
        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            r = subprocess.run(argv, text=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            (a.out / (label + '.txt')).write_text(stamp + '\n' + repr(e) + '\n')
            raise RuntimeError(label + ' failed') from e
        (a.out / (label + '.txt')).write_text(stamp + '\n' + repr(argv) + '\nexit=' + str(r.returncode) + '\n' + r.stdout)
        if check and r.returncode:
            raise RuntimeError(label + ' refused/failed; stop')
        return r

    def smi(*args):
        return ['nvidia-smi', '-i', a.gpu_uuid, *args]

    try:
        if sudo:
            run('sudo', sudo + ['true'])
        info = run('identity', smi('--query-gpu=name,uuid,mig.mode.current,persistence_mode', '--format=csv,noheader')).stdout.strip()
        fields = [x.strip() for x in info.split(',')]
        if len(fields) != 4 or 'H100' not in fields[0] or fields[1] != a.gpu_uuid or fields[2].lower() != 'disabled':
            raise RuntimeError('Identity/MIG check failed; stop')
        # The operator must verify SXM/dedication from the product, not infer it from this name.
        prior = fields[3].lower()
        if prior not in ('enabled', 'disabled'):
            raise RuntimeError('Unknown persistence state')
        run('before', smi('-q', '-d', 'CLOCK,SUPPORTED_CLOCKS'))
        clocks = run('supported', smi('--query-supported-clocks=gr', '--format=csv,noheader,nounits')).stdout
        values = [int(x.strip()) for x in clocks.splitlines() if re.fullmatch(r'\s*\d+\s*', x)]
        if not values:
            raise RuntimeError('No numeric supported graphics clocks')
        if prior == 'disabled':
            persistence_changed = True  # attempt restoration even if setter partially fails
            run('persistence', sudo + smi('-pm', '1'))
        maximum = max(values)
        locked = True  # reset after a partially failing setter too
        run('lock', sudo + smi('-lgc', f'{maximum},{maximum}'))
        run('readback', smi('-q', '-d', 'CLOCK'))
        log_file = (a.out / 'clock-100ms.csv').open('w')
        logger = subprocess.Popen(smi('--query-gpu=timestamp,uuid,clocks.sm,clocks.mem,pstate,power.draw', '--format=csv', '-lms', '100'), stdout=log_file, stderr=subprocess.STDOUT)
        time.sleep(0.3)
        if logger.poll() is not None or (a.out / 'clock-100ms.csv').stat().st_size == 0:
            raise RuntimeError('Clock logger did not start')
        run('profiling-config', ['cat', '/proc/driver/nvidia/params'])
        # CUDA_VISIBLE_DEVICES makes the selected UUID logical device zero in the smoke process.
        env_cmd = ['env', 'CUDA_VISIBLE_DEVICES=' + a.gpu_uuid]
        cmd = env_cmd + ['ncu', '--target-processes', 'all', '--launch-count', '1', '--metrics', 'dram__bytes_read.sum', str(smoke)]
        r = run('ncu-default', cmd, check=False)
        if r.returncode:
            if 'ERR_NVGPUCTRPERM' not in r.stdout and clock_failure(r.stdout):
                run('ncu-none-diagnostic', cmd[:-1] + ['--clock-control', 'none', str(smoke)], check=False)
            raise RuntimeError('Default NCU failed; diagnostic cannot qualify host')
        if not re.search(r'dram__bytes_read\.sum\s+\S+\s+[\d,.]+', r.stdout):
            raise RuntimeError('No actual numeric metric observed')
        if logger.poll() is not None:
            raise RuntimeError('Clock logger stopped during smoke')
        status = 0
    except Exception as e:
        (a.out / 'failure.txt').write_text(str(e) + '\n')
        print(e, file=sys.stderr)
    finally:
        if logger is not None:
            if logger.poll() is None:
                logger.terminate()
            try:
                logger.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.kill()
                logger.wait()
        if log_file:
            log_file.close()
        for needed, label, args in [
            (locked, 'reset-clock', ['-rgc']),
            (persistence_changed, 'restore-persistence', ['-pm', '0']),
        ]:
            if needed:
                try:
                    run(label, sudo + smi(*args))
                except Exception as e:
                    print('CLEANUP FAILED: ' + str(e), file=sys.stderr)
                    status = 1
        (a.out / 'status.txt').write_text(f'exit={status}\nNo benchmark or resource teardown performed.\n')
    return status


if __name__ == '__main__':
    sys.exit(main())
