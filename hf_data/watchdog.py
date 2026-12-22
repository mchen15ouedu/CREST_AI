"""Supervised worker processes for the long-running runners (gauge fleet and
ungauged nowcasts), and a heartbeat for their parent process.

ProcessPoolExecutor waits forever on a worker that stops computing. That froze
the ungauged shards and several fleet runners for days while their Spaces still
read RUNNING (2026-10-21, 12-09, 12-19, 12-22).

A gauge can legitimately run for many hours, so there is no time limit per
task. A worker counts as hung when its whole process tree (the worker and the
EF5 it started) neither uses CPU nor moves bytes for STALL_S. It then:
  1. logs where every thread of the worker is (faulthandler, on SIGUSR1),
  2. kills the worker with its EF5,
  3. starts a fresh worker and tries the task once more, then gives it up.
A worker that dies (e.g. out of memory) is replaced the same way; the executor
failed every remaining task instead.

Activity comes from /proc. Where that does not exist (Windows, macOS) nothing
is ever called hung. Stdlib only.
"""
from __future__ import annotations

import faulthandler
import multiprocessing
import multiprocessing.connection
import os
import signal
import sys
import tempfile
import threading
import time
from collections import deque

STALL_S = float(os.environ.get("WATCHDOG_STALL_MIN", "30")) * 60
CPU_MIN_S = 2.0                  # less CPU than this over STALL_S ...
IO_MIN_B = 1_000_000             # ... and fewer bytes than this = not working
TRACE_LINES = 60


# --------------------------------------------------------------------------- #
# activity of a process tree
# --------------------------------------------------------------------------- #
def _stat(pid: int, proc: str):
    """(parent pid, cpu ticks including reaped children) or None if gone."""
    try:
        with open(f"{proc}/{pid}/stat", "rb") as fh:
            f = fh.read().rpartition(b")")[2].split()    # the name may hold spaces
        return int(f[1]), sum(int(x) for x in f[11:15])
    except (OSError, ValueError, IndexError):
        return None


def tree_activity(pid: int, proc: str = "/proc"):
    """(cpu seconds, bytes read + written) of `pid` and its descendants, or
    None if /proc cannot say."""
    try:
        pids = [int(d) for d in os.listdir(proc) if d.isdigit()]
        hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    except (OSError, ValueError):
        return None
    st = {p: s for p in pids if (s := _stat(p, proc))}
    if pid not in st:
        return None
    kids: dict = {}
    for p, (pp, _) in st.items():
        kids.setdefault(pp, []).append(p)
    cpu = nbytes = 0
    todo = [pid]
    while todo:
        p = todo.pop()
        todo += kids.get(p, [])
        cpu += st[p][1]
        try:
            with open(f"{proc}/{p}/io") as fh:
                nbytes += sum(int(ln.split()[1]) for ln in fh
                              if ln.startswith(("rchar", "wchar")))
        except (OSError, ValueError, IndexError):
            pass
    return cpu / hz, nbytes


class StallClock:
    """Seconds since a process tree last did real work."""

    def __init__(self, now: float):
        self.since, self.mark = now, None

    def idle_s(self, now: float, act) -> float:
        if act is None:                              # unknown is not idle
            self.since, self.mark = now, None
        elif (self.mark is None or act[0] < self.mark[0] or act[1] < self.mark[1]
              or act[0] - self.mark[0] >= CPU_MIN_S
              or act[1] - self.mark[1] >= IO_MIN_B):
            # a drop means a child process ended: that is progress too
            self.since, self.mark = now, act
        return now - self.since


# --------------------------------------------------------------------------- #
# one worker process
# --------------------------------------------------------------------------- #
def _worker_main(conn, fn, trace_path):
    if hasattr(os, "setsid"):
        os.setsid()                                  # EF5 dies with this worker
    if hasattr(faulthandler, "register"):
        faulthandler.register(signal.SIGUSR1, file=open(trace_path, "w"), all_threads=True)
    while True:
        try:
            args = conn.recv()
        except EOFError:                             # the parent is gone
            return
        try:
            out = (fn(*args), None)
        except Exception as e:
            out = (None, f"{type(e).__name__}: {e}")
        try:
            conn.send(out)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:                       # result does not pickle
            conn.send((None, f"{type(e).__name__}: {e}"))


class _Worker:
    def __init__(self, ctx, fn, n):
        self.trace_path = os.path.join(tempfile.gettempdir(),
                                       f"crest_watchdog_{os.getpid()}_{n}.txt")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, fn, self.trace_path),
                                daemon=True)
        self.proc.start()
        child.close()                                # so a dead worker reads as EOF
        self.task = None                             # (key, args, tries)
        self.clock = None

    def give(self, task):
        self.task, self.clock = task, StallClock(time.monotonic())
        try:
            self.conn.send(task[1])
        except OSError:
            pass                                     # already dead: seen as EOF

    def trace(self) -> str:
        """Every thread's stack, as the worker itself writes it."""
        if not hasattr(faulthandler, "register"):
            return ""
        try:
            os.kill(self.proc.pid, signal.SIGUSR1)
            time.sleep(2)
            with open(self.trace_path, errors="replace") as fh:
                return fh.read()
        except OSError:
            return ""

    def kill(self):
        try:
            if hasattr(os, "killpg"):
                os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            self.proc.kill()                         # also before its setsid ran
            self.proc.join(10)
        finally:
            self.conn.close()
            try:
                os.remove(self.trace_path)
            except OSError:
                pass


def _where(trace: str, n: int = 3) -> str:
    """Innermost frames of the main thread (faulthandler prints it last)."""
    block = trace.rsplit("most recent call first", 1)[-1]
    fr = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("File ")]
    return " < ".join(f.replace("File ", "", 1) for f in fr[:n])


# --------------------------------------------------------------------------- #
# the pool
# --------------------------------------------------------------------------- #
def run_tasks(fn, tasks, workers: int, *, stall_s: float | None = None, retries: int = 1,
              log=None, beat=None, poll_s: float = 5.0, check_s: float = 60.0,
              activity=tree_activity):
    """Run fn(*args) for each (key, args) in `workers` spawned processes and
    yield (key, result, error) as they finish; error is None or "Type: text".

    spawn, never fork: a forked worker inherits hf-xet's locks mid-state and
    deadlocks. `beat()` is called on every turn of the loop (see Heartbeat)."""
    stall_s = STALL_S if stall_s is None else stall_s
    log = log or (lambda s: print(s, flush=True))
    ctx = multiprocessing.get_context("spawn")
    todo = deque((k, tuple(a), 0) for k, a in tasks)
    pool: list = []
    made = 0
    last_check = time.monotonic()

    def replace(w, why):
        """Kill w; its task goes back to the front, or is given up."""
        key, args, tries = w.task
        w.kill()
        pool.remove(w)
        if tries < retries:
            log(f"[watchdog] {key}: {why}; trying it once more in a new worker")
            todo.appendleft((key, args, tries + 1))
            return None
        log(f"[watchdog] {key}: {why}; giving up on it for this pass")
        return key, None, f"WorkerLost: {why}"

    try:
        while todo or any(w.task for w in pool):
            if beat:
                beat()
            for w in pool:
                if w.task is None and todo:
                    w.give(todo.popleft())
            while todo and len(pool) < max(1, workers):
                made += 1
                w = _Worker(ctx, fn, made)
                pool.append(w)
                w.give(todo.popleft())
            busy = {w.conn: w for w in pool if w.task}
            ready = multiprocessing.connection.wait(list(busy), timeout=poll_s)
            for c in ready:
                w = busy[c]
                try:
                    res, err = c.recv()
                except (EOFError, OSError):
                    w.proc.join(5)
                    lost = replace(w, f"worker died (exit code {w.proc.exitcode})")
                    if lost:
                        yield lost
                    continue
                key, w.task = w.task[0], None
                yield key, res, err
            now = time.monotonic()
            if now - last_check < check_s:
                continue
            last_check = now
            for w in [w for w in pool if w.task]:
                idle = w.clock.idle_s(now, activity(w.proc.pid))
                if idle < stall_s or w.conn.poll():
                    continue
                tr = w.trace()
                log(f"[watchdog] {w.task[0]}: worker {w.proc.pid} did nothing for "
                    f"{idle / 60:.0f} min; its threads:")
                for ln in tr.splitlines()[-TRACE_LINES:]:
                    log(f"[watchdog]   {ln}")
                lost = replace(w, f"hung {idle / 60:.0f} min at {_where(tr) or '?'}")
                if lost:
                    yield lost
    finally:
        for w in pool:
            w.kill()


# --------------------------------------------------------------------------- #
# the parent process
# --------------------------------------------------------------------------- #
class Heartbeat:
    """Notices when the parent's own loop stops (e.g. in an upload): if beat()
    is not called for limit_s, log every thread's stack and call on_stall()."""

    def __init__(self, limit_s: float, on_stall, log=None, check_s: float = 60.0):
        self.limit_s, self.on_stall, self.check_s = limit_s, on_stall, check_s
        self.log = log or (lambda s: print(s, flush=True))
        self._t = time.monotonic()

    def beat(self):
        self._t = time.monotonic()

    def start(self) -> "Heartbeat":
        self.beat()
        threading.Thread(target=self._run, daemon=True, name="heartbeat").start()
        return self

    def _run(self):
        while True:
            time.sleep(self.check_s)
            idle = time.monotonic() - self._t
            if idle < self.limit_s:
                continue
            try:
                self.log(f"[watchdog] the main loop stopped for {idle / 60:.0f} min; threads:")
                with tempfile.TemporaryFile("w+") as fh:
                    faulthandler.dump_traceback(fh, all_threads=True)
                    fh.seek(0)
                    for ln in fh.read().splitlines()[-TRACE_LINES:]:
                        self.log(f"[watchdog]   {ln}")
            finally:
                self.on_stall()
                self.beat()


def kill_children():
    """SIGKILL this process's workers and whatever they started."""
    for p in multiprocessing.active_children():
        try:
            if hasattr(os, "killpg"):
                os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.kill()


def relaunch(script: str):
    """Replace this process with a fresh `python script`: same container, same
    /tmp cache, so the runner resumes warm. Stuck threads cannot block it."""
    kill_children()
    script = os.path.abspath(script)
    os.chdir(os.path.dirname(script))                # the cwd may be re-cloned
    os.execv(sys.executable, [sys.executable, script])
