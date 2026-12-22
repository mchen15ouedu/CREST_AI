"""hf_data.watchdog: hung and dead workers are replaced, busy ones left alone.
The end-to-end hang tests need /proc and signals, so they run on Linux only."""
import importlib.util
import os
import subprocess
import sys
import textwrap
import time
from datetime import datetime

import pytest

from hf_data import watchdog as wd

linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---- work done in the spawned workers -----------------------------------------
def double(x):
    return 2 * x


def boom(x):
    raise ValueError(f"bad {x}")


def die(x):
    if x == 1:
        os._exit(9)
    return x


def die_once(x, marker):
    if x == 1 and not os.path.exists(marker):
        open(marker, "w").close()
        os._exit(9)
    return x


def stuck_in_here(x, pidfile):
    """Item 1 starts a child (as EF5 is) and waits forever, using no CPU."""
    if x == 1:
        p = subprocess.Popen(["sleep", "600"])
        with open(pidfile, "a") as fh:
            fh.write(f"{p.pid}\n")
        p.wait()
    return x


def busy(x, seconds):
    t = time.time()
    while time.time() - t < seconds:
        pass
    return x


def busy_child(x, seconds):
    subprocess.run([sys.executable, "-c",
                    f"import time\nt=time.time()\nwhile time.time()-t<{seconds}: pass"])
    return x


def run(fn, items, **kw):
    logs = []
    kw.setdefault("poll_s", 0.2)
    out = {k: (r, e) for k, r, e in wd.run_tasks(fn, items, 2, log=logs.append, **kw)}
    return out, logs


# ---- the pool --------------------------------------------------------------------
def test_results_errors_and_beats():
    beats = []
    out, _ = run(double, [(i, (i,)) for i in range(5)], beat=lambda: beats.append(1))
    assert out == {i: (2 * i, None) for i in range(5)} and beats
    out, _ = run(boom, [("a", (7,))])
    assert out == {"a": (None, "ValueError: bad 7")}


def test_a_dead_worker_does_not_fail_the_other_tasks():
    out, logs = run(die, [(i, (i,)) for i in range(4)])
    assert {k: v for k, v in out.items() if k != 1} == {i: (i, None) for i in (0, 2, 3)}
    assert out[1][0] is None and "exit code 9" in out[1][1]
    assert sum("trying it once more" in ln for ln in logs) == 1


def test_a_task_that_succeeds_the_second_time_counts_as_done(tmp_path):
    m = str(tmp_path / "m")
    out, _ = run(die_once, [(i, (i, m)) for i in range(3)])
    assert out == {i: (i, None) for i in range(3)}


# ---- activity ---------------------------------------------------------------------
def test_stall_clock():
    c = wd.StallClock(0)
    assert c.idle_s(10, (1.0, 0)) == 0                  # first look
    assert c.idle_s(100, (1.5, 10)) == 90               # a trickle is not work
    assert c.idle_s(200, (3.1, 10)) == 0                # CPU
    assert c.idle_s(300, (3.1, 2_000_000)) == 0         # bytes
    assert c.idle_s(400, (0.5, 2_000_000)) == 0         # a child ended
    assert c.idle_s(500, (0.5, 2_000_000)) == 100
    assert c.idle_s(600, None) == 0                     # unknown is not idle


def test_tree_activity_sums_descendants(tmp_path):
    def proc(pid, ppid, ticks, io):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text(
            f"{pid} (a (b) c) S {ppid} 1 1 0 0 0 0 0 0 0 {ticks} 0 0 0 20 0 1\n")
        (d / "io").write_text(f"rchar: {io}\nwchar: 1\nsyscr: 5\n")
    proc(10, 1, 100, 1000)
    proc(11, 10, 200, 2000)
    proc(12, 11, 300, 3000)
    proc(99, 1, 9999, 9999)                             # someone else's process
    hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    assert wd.tree_activity(10, str(tmp_path)) == (600 / hz, 6003)
    assert wd.tree_activity(55, str(tmp_path)) is None


def test_where_names_the_innermost_frames():
    tr = ('Thread 0x1 (most recent call first):\n  File "t.py", line 1 in other\n\n'
          'Current thread 0x2 (most recent call first):\n'
          '  File "xet.py", line 5 in upload\n  File "hub.py", line 9 in commit\n')
    assert wd._where(tr) == '"xet.py", line 5 in upload < "hub.py", line 9 in commit'


# ---- end to end -------------------------------------------------------------------
def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@linux
def test_a_hung_worker_is_traced_killed_and_the_rest_finish(tmp_path):
    pf = str(tmp_path / "pids")
    out, logs = run(stuck_in_here, [(i, (i, pf)) for i in range(4)], stall_s=4, check_s=1)
    assert {k: v for k, v in out.items() if k != 1} == {i: (i, None) for i in (0, 2, 3)}
    assert out[1][0] is None and "hung" in out[1][1]
    assert any("stuck_in_here" in ln for ln in logs)    # the trace says where
    pids = open(pf).read().split()
    assert len(pids) == 2                               # tried twice
    time.sleep(0.5)
    assert not any(_alive(p) for p in pids)             # its EF5 died with it


@linux
@pytest.mark.parametrize("fn", [busy, busy_child])
def test_a_busy_worker_is_left_alone(fn):
    out, logs = run(fn, [(0, (0, 12))], stall_s=5, check_s=1)
    assert out == {0: (0, None)} and logs == []


@linux
def test_a_stopped_parent_is_relaunched_in_place(tmp_path):
    script = tmp_path / "runner.py"
    script.write_text(textwrap.dedent(f"""
        import os, sys, threading, time
        sys.path.insert(0, {ROOT!r})
        from hf_data import watchdog
        def never_returns():
            threading.Event().wait()
        if __name__ == "__main__":
            print("boot", os.getpid(), flush=True)
            if os.path.exists("second"):
                sys.exit(0)
            open("second", "w").close()
            watchdog.Heartbeat(2, lambda: watchdog.relaunch(__file__), check_s=0.5).start()
            never_returns()
    """))
    p = subprocess.run([sys.executable, str(script)], cwd=tmp_path, timeout=40,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    boots = [ln for ln in p.stdout.splitlines() if ln.startswith("boot")]
    assert len(boots) == 2 and boots[0] == boots[1]     # same pid: container survives
    assert "never_returns" in p.stdout


# ---- the ungauged runner's use of it -------------------------------------------------
def test_ungauged_pass_counts_a_lost_worker_as_a_failure(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "ungauged_runner", os.path.join(ROOT, "ungauged_space", "runner.py"))
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    logs, sent = [], []
    monkeypatch.setattr(r, "_log", logs.append)
    monkeypatch.setattr(r, "_all_points", lambda: [{"id": "V1", "lon": -90.0},
                                                   {"id": "V2", "lon": -90.0}])
    monkeypatch.setattr(r, "_keys_for", lambda vp, lon: (vp + "a", vp + "b"))

    def tasks(fn, items, workers, log=None, beat=None):
        assert fn is r.run_one
        assert [(k, a[0], a[2]) for k, a in items] == [("V1", "V1", True), ("V2", "V2", True)]
        yield "V1", None, "WorkerLost: hung 30 min at x"
        yield "V2", {"vp": "V2", "ok": True, "injected": True, "has_upstream": True}, None
    monkeypatch.setattr(wd, "run_tasks", tasks)
    from hf_data import ungaugednow_store
    monkeypatch.setattr(ungaugednow_store, "build_table", lambda recs, t0: recs)
    monkeypatch.setattr(ungaugednow_store, "upload_latest", lambda t, tag: sent.append(t))
    r.run_pass(datetime(2026, 12, 22, 19))
    assert (r.state["ok"], r.state["fail"]) == (1, 1)
    assert [x["vp"] for x in sent[0]] == ["V2"]
