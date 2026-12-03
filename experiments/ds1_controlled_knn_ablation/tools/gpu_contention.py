"""Read-only GPU contention check (never signals or terminates any process).

Call `check()` BEFORE this process initialises CUDA: every compute process then listed on the target GPU belongs to
someone else.  Uses only machine-readable queries (no column guessing):
  nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits
Target GPU = UUID of torch cuda:<device_index> (looked up in a short-lived child process), else CUDA_VISIBLE_DEVICES,
else nvidia-smi index 0.  Contended if any foreign compute process is on the target GPU, or the median of
`samples` utilisation readings is >= util_threshold percent.
"""
import json
import os
import statistics
import subprocess
import sys
import time


def parse_gpus(text):
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        def num(x):
            try:
                return float(x)
            except ValueError:
                return None
        gpus.append({'index': int(parts[0]), 'uuid': parts[1], 'util': num(parts[2]), 'mem_used': num(parts[3]),
                     'mem_total': num(parts[4])})
    return gpus


def parse_apps(text):
    apps = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 4 or not parts[0].upper().startswith(('GPU-', 'MIG-')):
            continue                                   # header lines, "No running processes found", blanks
        pid = int(parts[1]) if parts[1].isdigit() else None      # [N/A] / [Not Found] inside containers -> None
        try:
            mem = float(parts[3])
        except ValueError:
            mem = None
        apps.append({'gpu_uuid': parts[0], 'pid': pid, 'name': parts[2], 'used_memory_MiB': mem})
    return apps


def _smi(args):
    return subprocess.run(['nvidia-smi'] + args, capture_output=True, text=True, timeout=30).stdout


def target_uuid(device_index=0):
    code = 'import torch,sys; p=torch.cuda.get_device_properties(%d); print("GPU-"+str(p.uuid) if not str(p.uuid).startswith(("GPU-","MIG-")) else p.uuid)' % device_index
    try:
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120).stdout.strip()
        if out.startswith(('GPU-', 'MIG-')):
            return out.splitlines()[-1], 'torch'
    except Exception:                                  # noqa: BLE001
        pass
    vis = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[device_index:device_index + 1]
    return (vis[0].strip() if vis and vis[0].strip() else str(device_index)), 'CUDA_VISIBLE_DEVICES/index'


def decide(gpus, apps, target, own_pids, util_samples, util_threshold=10.0):
    gpu = next((g for g in gpus if g['uuid'] == target or str(g['index']) == str(target)), None)
    if gpu is None:
        return {'contended': True, 'reason': 'target GPU %r not found in nvidia-smi output' % target}
    foreign = [p for p in apps if p['gpu_uuid'] == gpu['uuid'] and (p['pid'] is None or p['pid'] not in own_pids)]
    med = statistics.median(util_samples) if util_samples else None
    reasons = []
    if foreign:
        reasons.append('%d foreign compute process(es): %s' % (len(foreign), ', '.join(
            '%s(pid %s, owner %s, %s MiB)' % (p['name'], p['pid'], p.get('owner'), p['used_memory_MiB']) for p in foreign)))
    if med is not None and med >= util_threshold:
        reasons.append('median utilisation %.0f%% >= %.0f%%' % (med, util_threshold))
    return {'contended': bool(reasons), 'reason': '; '.join(reasons) or 'idle', 'gpu': gpu, 'foreign': foreign,
            'util_samples': util_samples, 'util_median': med}


def check(device_index=0, samples=5, interval=0.5, util_threshold=10.0):
    target, how = target_uuid(device_index)
    util = []
    gpus = []
    for _ in range(samples):
        gpus = parse_gpus(_smi(['--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total',
                                '--format=csv,noheader,nounits']))
        g = next((x for x in gpus if x['uuid'] == target or str(x['index']) == str(target)), None)
        if g is not None and g['util'] is not None:
            util.append(g['util'])
        time.sleep(interval)
    apps = parse_apps(_smi(['--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader,nounits']))
    for p in apps:                                      # owner / executable, read-only
        if p['pid'] is not None:
            try:
                p['owner'] = subprocess.run(['ps', '-o', 'user=', '-p', str(p['pid'])], capture_output=True, text=True).stdout.strip() or None
                p['exe'] = subprocess.run(['ps', '-o', 'args=', '-p', str(p['pid'])], capture_output=True, text=True).stdout.strip()[:200] or None
            except Exception:                           # noqa: BLE001
                pass
    r = decide(gpus, apps, target, {os.getpid()}, util, util_threshold)
    r['target'] = target
    r['target_from'] = how
    return r


if __name__ == '__main__':
    print(json.dumps(check(int(sys.argv[1]) if len(sys.argv) > 1 else 0), indent=1, default=str))
