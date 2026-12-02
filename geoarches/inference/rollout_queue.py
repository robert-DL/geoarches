"""
Work-queue driver for large evaluation rollouts (many inits x members, e.g. S2S), with
the same configs and rollout classes as rollout.py.

Tasks are (init date, member) pairs: the dates of rollout_kwargs (start_datestring,
end_datestring, freq, days_of_month) x members first_member .. first_member+num_members-1,
in order of init date, then member, so complete ensembles accumulate date by date.

Every worker process (queue.procs_per_gpu per visible GPU) loads the model once, then
walks through the task list and claims the next open task by creating
<root>/_queue/<init>_member_<m>.claim exclusively (O_EXCL), runs that single init with
the configured rollout class and removes the claim. <root> is the parent of
rollout.output_path, i.e. the directory holding member_<m>/ as in rollout.py.

A task is done when output_<init>.nc exists in <root>/member_<m>/ or in the regridded
twin <root><queue.done_suffix>/member_<m>/ (scripts/regrid_watch.py moves finished files
there). Several jobs can share one queue. Claims of jobs that are no longer running
(timeout, crash) are removed when a job starts (squeue). Seeds depend only on (member,
init, step), see Rollout.call_model, so results do not depend on which worker ran a task.

A worker stops claiming when the time left before ROLLOUT_DEADLINE (env, epoch seconds)
is below 1.2 x its slowest task so far (queue.first_task_minutes before its first task),
and after queue.max_failures consecutive failures. Tasks whose inputs are not in the
dataset yet (e.g. a year whose ERA5 file is not indexed) are skipped, not claimed.

Usage (see submit_s2s_rollouts.sh):
    python -m geoarches.inference.rollout_queue --config-name=rollout_awgen_lead_lagged \
        ++modelpaths=... "++ckpt_fname='checkpoint_global_step=20000.ckpt'" \
        ++rollout.output_path=data/output/s2s/<TAG>/rollout ++num_members=10 \
        ++queue.procs_per_gpu=2 ++queue.first_task_minutes=30
"""

import os
import socket
import subprocess
import time
import traceback

import hydra
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp

from geoarches.inference.rollout import _as_list, _setup


def _queue_cfg(cfg):
    q = dict(cfg.get("queue") or {})
    q.setdefault("procs_per_gpu", 1)
    q.setdefault("first_task_minutes", 30.0)
    q.setdefault("done_suffix", "_1p5")
    q.setdefault("max_failures", 3)
    return q


def _root(cfg):
    return os.path.dirname(str(cfg.rollout.output_path).rstrip("/"))


def _tasks(cfg):
    kw = cfg.rollout_kwargs
    dates = pd.date_range(kw.start_datestring, kw.end_datestring, freq=kw.freq)
    if kw.get("days_of_month") is not None:
        dates = dates[dates.day.isin(list(kw.days_of_month))]
    first = cfg.get("first_member", 0)
    members = range(first, first + cfg.get("num_members", 1))
    return [(d, m) for d in dates for m in members]


def _fname(date):
    return f"output_{date:%Y-%m-%dT%H}.nc"


def _done(root, suffix, date, m):
    name = os.path.join(f"member_{m}", _fname(date))
    return os.path.exists(os.path.join(root, name)) or os.path.exists(
        os.path.join(root + suffix, name)
    )


def _claim_path(root, date, m):
    return os.path.join(root, "_queue", f"{date:%Y-%m-%dT%H}_member_{m}.claim")


def _claim(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    os.write(fd, f"{job} {socket.gethostname()} {os.getpid()} {time.time():.0f}\n".encode())
    os.close(fd)
    return True


def clean_stale_claims(root):
    """Removes claims whose Slurm job is no longer running (or that carry no job id)."""
    qdir = os.path.join(root, "_queue")
    claims = [f for f in os.listdir(qdir) if f.endswith(".claim")]
    if not claims:
        return
    user = os.environ.get("USER", "")
    out = subprocess.run(
        ["squeue", "-h", "-u", user, "-o", "%A"], capture_output=True, text=True, check=True
    ).stdout
    running = set(out.split())
    removed = 0
    for f in claims:
        p = os.path.join(qdir, f)
        try:
            job = open(p).read().split()[0]
        except (OSError, IndexError):
            continue
        if job not in running:
            os.remove(p)
            removed += 1
    print(f"queue {qdir}: removed {removed} stale of {len(claims)} claims", flush=True)


def _input_times(dataset, date, lagged):
    """Timestamps the dataset must hold for this init: per strand start s, the state at s,
    prev_state at s - lead_time_hours and next_state at s + target_lead_hours (loaded by
    Era5Forecast.__getitem__ even though the rollout does not use it)."""
    lt = dataset.lead_time_hours
    n = dataset.target_lead_hours // lt
    starts = [date - pd.Timedelta(hours=j * lt) for j in range(n if lagged else 1)]
    times = []
    for s in starts:
        times += [s, s - pd.Timedelta(hours=lt), s + pd.Timedelta(hours=dataset.target_lead_hours)]
    return [np.datetime64(t.to_datetime64(), "ns") for t in times]


def worker(rank, cfg, gpu_ids, deadline):
    q = _queue_cfg(cfg)
    gpu = gpu_ids[rank % len(gpu_ids)]
    torch.cuda.set_device(gpu)
    module, dataset = _setup(cfg, _as_list(cfg.modelpaths)[0], device=f"cuda:{gpu}")
    root = _root(cfg)
    lagged = str(cfg.rollout._target_).endswith("LaggedForecast")
    available = {np.datetime64(t, "ns") for t in dataset.nptime_to_loc_info}

    job = os.environ.get("SLURM_JOB_ID", "nojob")
    log = open(os.path.join(root, "_queue", f"timings_{job}_{rank}.csv"), "a")
    slowest = 60.0 * q["first_task_minutes"]  # replaced by the measured maximum
    measured, failures = [], 0
    for date, m in _tasks(cfg):
        if _done(root, q["done_suffix"], date, m):
            continue
        if any(t not in available for t in _input_times(dataset, date, lagged)):
            continue
        if deadline - time.time() < 1.2 * slowest:
            print(f"[worker {rank}] deadline: stop claiming", flush=True)
            break
        claim = _claim_path(root, date, m)
        if not _claim(claim):
            continue
        # Re-check after claiming: another job may have finished it in between.
        if _done(root, q["done_suffix"], date, m):
            os.remove(claim)
            continue
        start = time.time()
        try:
            rollout_op = hydra.utils.instantiate(
                cfg.rollout,
                module,
                dataset,
                output_path=os.path.join(root, f"member_{m}"),
                member_idx=m,
            )
            day = f"{date:%Y-%m-%d}"
            rollout_op.rollout(start_datestring=day, end_datestring=day, freq="1D")
            failures = 0
            measured.append(time.time() - start)
            slowest = max(measured)
        except Exception:  # noqa: BLE001 - keep the worker alive, record and go on
            failures += 1
            traceback.print_exc()
            with open(
                os.path.join(root, "_queue", f"failed_{date:%Y-%m-%dT%H}_member_{m}.txt"), "a"
            ) as f:
                f.write(f"job {job} rank {rank} gpu {gpu}\n{traceback.format_exc()}\n")
            if failures >= q["max_failures"]:
                print(f"[worker {rank}] {failures} consecutive failures, stopping", flush=True)
                os.remove(claim)
                break
        finally:
            if os.path.exists(claim):
                os.remove(claim)
        took = time.time() - start
        ok = int(failures == 0)
        log.write(
            f"{date:%Y-%m-%d},{m},{took:.1f},{ok},{socket.gethostname()},{gpu},{q['procs_per_gpu']}\n"
        )
        log.flush()
        print(f"[worker {rank}] {date:%Y-%m-%d} member {m}: {took / 60:.1f} min", flush=True)
    log.close()


@hydra.main(config_path="../configs", config_name="rollout_awgen_lead_cycled")
def main(cfg):
    q = _queue_cfg(cfg)
    root = _root(cfg)
    os.makedirs(os.path.join(root, "_queue"), exist_ok=True)
    clean_stale_claims(root)

    deadline = float(os.environ.get("ROLLOUT_DEADLINE", time.time() + 365 * 86400))
    ngpus = torch.cuda.device_count()
    assert ngpus > 0, "rollout_queue needs at least one GPU"
    nprocs = ngpus * int(q["procs_per_gpu"])
    tasks = _tasks(cfg)
    todo = sum(not _done(root, q["done_suffix"], d, m) for d, m in tasks)
    print(
        f"queue {root}: {len(tasks)} tasks, {todo} not done; {nprocs} workers on {ngpus} GPUs; "
        f"{(deadline - time.time()) / 3600:.1f} h to the deadline",
        flush=True,
    )
    mp.spawn(worker, args=(cfg, list(range(ngpus)), deadline), nprocs=nprocs)


if __name__ == "__main__":
    main()
