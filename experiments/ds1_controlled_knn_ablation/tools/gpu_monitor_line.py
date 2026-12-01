#!/usr/bin/env python
"""One CSV line for runs/seed_1/gpu_monitor.csv (read-only nvidia-smi / ps; never touches any process):
   unix_time,contended_by_other_users,util_median,own_procs,other_procs
Our own training processes (same user) do not count as contention; another user's compute process does."""
import getpass, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_contention import check                                   # noqa: E402

r = check(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
me = getpass.getuser()
procs = r.get('foreign', []) or []
other = [p for p in procs if p.get('owner') != me]            # unknown owner counts as another user (conservative)
own = [p for p in procs if p.get('owner') == me]
desc = ';'.join(f"{p.get('owner')}:{p.get('pid')}:{p.get('used_memory_MiB')}MiB" for p in other)
print(f"{int(time.time())},{bool(other) or 'not found' in r.get('reason', '')},{r.get('util_median')},{len(own)},{desc}")
