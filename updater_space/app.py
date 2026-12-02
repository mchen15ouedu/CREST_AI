"""CREST_updater — HF Space that refreshes every CREST_demo data feed.

The heavy data refresh (NARR temp, MRMS precip, PET, USGS gauge obs) runs HERE,
on HF's own network — next to the CREST_data / CREST_state repos the updaters
write to — instead of on the user's local machine. The weekly local routine only
has to WAKE this Space and poll until the run finishes.

Behavior:
  * On container start, a full update run launches automatically after a short
    delay (UPDATER_AUTO=1, default) — so simply waking a sleeping Space does the
    job. Every updater is idempotent/append-only, so restarts are harmless.
  * POST /api/run  [?feeds=temp,pet,mrms,usgs&key=...]  starts a run explicitly
    (409 if one is already going). If UPDATER_KEY is set (Space secret), the
    key param/header must match it.
  * GET  /api/status  -> {running, started, finished, results, log_tail} — the
    per-feed summary lines the scripts print, plus the freshness block.
  * GET  /  -> tiny status page (also what a wake-up ping hits).

Runs each scripts/update_*.py as a subprocess (same entry points as local runs)
with HF_TOKEN from the Space secret. The freshness check runs last and its
report is included in the status. Nothing here holds state across restarts —
the store repos ARE the state.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, PlainTextResponse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
# Priority order (user: nowcast > 2-D inundation > data update): the hourly
# nowcast inputs + nowcast run first, the heavy archive feeds after, so a full
# (weekly / manual) run never holds the nowcast or the 2-D tick behind them.
FEEDS = ["mrms_recent", "nowcast", "usgs", "temp", "pet", "mrms"]
SCRIPTS = {
    "temp": "update_temp_narr.py",
    "pet": "update_pet.py",
    "mrms": "update_mrms.py",
    "mrms_recent": "update_mrms_recent.py",   # rolling Pass1 for AI nowcasting
    "nowcast": "run_nowcast_all.py",          # DI-LSTM nowcasts for all gauges
    "usgs": "update_usgs_obs.py",
    "check": "check_forcing_freshness.py",
}
AUTO = os.environ.get("UPDATER_AUTO", "1") == "1"
# what a wake-up auto-run refreshes. The 6-hourly nowcast wake sets this Space
# variable to "mrms_recent" (light: ~6 small files) so waking is cheap; the
# weekly routine POSTs /api/run explicitly for the full refresh.
AUTO_FEEDS = [f for f in os.environ.get("UPDATER_AUTO_FEEDS", ",".join(FEEDS)).split(",")
              if f in SCRIPTS and f != "check"] or FEEDS
AUTO_DELAY_S = float(os.environ.get("UPDATER_AUTO_DELAY_S", "20"))
KEY = os.environ.get("UPDATER_KEY", "")

# --- self-heal ------------------------------------------------------------
# The light hourly wake (AUTO_FEEDS = mrms_recent,nowcast) does NOT refresh the
# heavy store feeds (temp/pet/mrms); those used to rely on an external weekly
# /api/run that silently stopped, so PET rotted 33 days (2026-07-19 .. 08-20)
# while the freshness check flagged STALE into the void every hour. Fix: every
# wake ends with `check`, which reports each feed's lag — parse it and refresh
# any heavy feed that has fallen further behind than its own source lag allows.
# Store IS the state, so the decision is stateless (restart-safe); a per-feed
# cooldown just avoids re-hammering a source that is itself behind.
SELF_HEAL = os.environ.get("UPDATER_SELF_HEAL", "1") == "1"
HEAL_COOLDOWN_H = float(os.environ.get("UPDATER_HEAL_COOLDOWN_H", "3"))
# heal a feed when its store lag (days) exceeds this — set just above each
# source's real publish lag (PET ~1 d, MRMS Pass2 ~2-3 d, NARR temp ~2-3 wk),
# so a healthy feed never triggers but a stalled updater is caught within hours
HEAL_THRESH_D = {
    "pet":  float(os.environ.get("UPDATER_HEAL_PET_D", "2")),
    "mrms": float(os.environ.get("UPDATER_HEAL_MRMS_D", "4")),
    "temp": float(os.environ.get("UPDATER_HEAL_TEMP_D", "30")),
}
_last_heal: dict[str, float] = {}
_FRESH_LINE = re.compile(
    r"(MRMS recent|MRMS|PET|TEMP)\s+\S+\s+latest.*\(lag\s+([\d.]+)\s*([hd])\)")
_LABEL_TO_FEED = {"MRMS": "mrms", "PET": "pet", "TEMP": "temp"}


def _lags_from_freshness(lines: list[str]) -> dict[str, float]:
    """{feed: lag_in_days} parsed from check_forcing_freshness output.
    Only the heavy store feeds (mrms/pet/temp); 'MRMS recent' and USGS are
    ignored — the former is already in the hourly auto-run, the latter is a
    live probe with no store to refresh."""
    out: dict[str, float] = {}
    for l in lines:
        m = _FRESH_LINE.search(l)
        if not m:
            continue
        feed = _LABEL_TO_FEED.get(m.group(1))
        if not feed:                              # 'MRMS recent'
            continue
        # store already holds everything the source has published (e.g. TEMP
        # vs NARR's ~monthly releases): re-running the updater cannot help, and
        # the 227 MB NARR re-download blocked the hourly nowcast for up to
        # 3.5 h every cooldown cycle (2026-12-02). Not a stall -> no heal.
        if "caught up to the source" in l:
            continue
        lag = float(m.group(2)) / (24.0 if m.group(3) == "h" else 1.0)
        out[feed] = lag
    return out

app = FastAPI(title="CREST_updater")
_lock = threading.Lock()
_state = {
    "running": False,
    "started": None,          # iso ts of current/last run start
    "finished": None,         # iso ts of last run end
    "results": {},            # feed -> list of summary lines
    "freshness": [],          # lines from check_forcing_freshness
    "log": [],                # rolling combined log (bounded)
    "exit_codes": {},         # feed -> rc
}
_NOISE = ("UserWarning", "warnings.warn", "symlink", "Developer Mode",
          "activate developer", "unauthenticated", "To support", "see this article",
          "Cannot find gdalvrt", "FutureWarning", "DeprecationWarning")


def _log(line: str):
    line = line.rstrip()
    if not line or any(n in line for n in _NOISE):
        return
    _state["log"].append(line)
    del _state["log"][:-400]                      # keep the tail bounded
    print(line, flush=True)


def _run_script(feed: str, extra_args: list[str] | None = None) -> tuple[int, list[str]]:
    """Run one updater subprocess; returns (rc, its non-noise output lines)."""
    script = os.path.join(APP_DIR, "scripts", SCRIPTS[feed])
    env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_PROGRESS_BARS="1")
    lines: list[str] = []
    _log(f"=== {feed}: {SCRIPTS[feed]} ===")
    p = subprocess.Popen([sys.executable, script] + (extra_args or []),
                         cwd=APP_DIR, env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for raw in p.stdout:
        line = raw.rstrip()
        if line and not any(n in line for n in _NOISE):
            lines.append(line)
            _log(f"  {line}")
    rc = p.wait()
    if rc != 0:
        _log(f"  [{feed}] exited rc={rc}")
    return rc, lines


def _run_all(feeds: list[str]):
    try:
        _state["results"], _state["exit_codes"] = {}, {}
        _state["freshness"] = []
        _state["started"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _state["finished"] = None
        _state["last_feeds"] = list(feeds)
        for feed in feeds:
            rc, lines = _run_script(feed)
            _state["results"][feed] = lines
            _state["exit_codes"][feed] = rc
        rc, lines = _run_script("check")          # always end with the freshness report
        _state["freshness"] = lines
        _state["exit_codes"]["check"] = rc
        # 2-D tick (class 3) as soon as the fresh nowcast exists — BEFORE any
        # self-heal of the heavy archive feeds (class 4) below
        _ping_event_tick()                        # V25: hourly inundation tick

        # self-heal any heavy store feed the check found stalled (see notes at
        # HEAL_THRESH_D). Runs the same updater the weekly refresh would, then
        # re-checks so the reported freshness reflects the repair.
        if SELF_HEAL:
            lags = _lags_from_freshness(lines)
            now = time.time()
            heal = [f for f, thr in HEAL_THRESH_D.items()
                    if lags.get(f, 0.0) > thr and f not in feeds
                    and now - _last_heal.get(f, 0.0) > HEAL_COOLDOWN_H * 3600]
            if heal:
                _log(f"self-heal: {', '.join(f'{f} {lags[f]:.1f}d' for f in heal)} "
                     f"exceed refresh threshold — running their updaters")
                for f in heal:
                    _last_heal[f] = now
                    rc, hlines = _run_script(f)
                    _state["results"][f] = hlines
                    _state["exit_codes"][f] = rc
                rc, lines = _run_script("check")  # freshness after the repair
                _state["freshness"] = lines
                _state["exit_codes"]["check"] = rc

        _log("=== run complete ===")
    except Exception as e:                        # keep the app alive whatever happens
        _log(f"run crashed: {e!r}")
    finally:
        _state["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _state["running"] = False
        _lock.release()


def _ping_event_tick():
    """After the hourly refresh, nudge the app Space to advance inundation
    episodes (re-simulate active ones at the fresh t0, start new tier-3
    triggers, end episodes whose gauge flow receded to normal)."""
    if os.environ.get("EVENT_TICK", "1") != "1":
        return
    url = os.environ.get("EVENT_TICK_URL",
                         "https://vincewin-crest-demo.hf.space/api/event_tick")
    try:
        import urllib.request
        req = urllib.request.Request(url, method="POST")
        with urllib.request.urlopen(req, timeout=45) as r:
            _log(f"event tick -> HTTP {r.status}")
    except Exception as e:
        _log(f"event tick failed: {type(e).__name__}")


def _start(feeds: list[str]) -> bool:
    if not _lock.acquire(blocking=False):
        return False
    _state["running"] = True
    threading.Thread(target=_run_all, args=(feeds,), daemon=True).start()
    return True


@app.get("/", response_class=PlainTextResponse)
def root():
    s = "running" if _state["running"] else ("idle" if _state["finished"] else "starting")
    return (f"CREST_updater — refreshes CREST_demo data feeds (temp/pet/mrms/mrms_recent/usgs)\n"
            f"state: {s}   started: {_state['started']}   finished: {_state['finished']}\n"
            f"POST /api/run to trigger, GET /api/status for details\n")


@app.get("/api/status")
def status():
    return JSONResponse({k: _state[k] for k in
                         ("running", "started", "finished", "results",
                          "freshness", "exit_codes")} | {"log_tail": _state["log"][-60:]})


@app.post("/api/run")
def run(feeds: str = "", key: str = ""):
    if KEY and key != KEY:
        return JSONResponse({"error": "bad key"}, status_code=403)
    want = [f for f in (feeds.split(",") if feeds else FEEDS) if f in SCRIPTS and f != "check"]
    if not want:
        want = FEEDS
    want = sorted(dict.fromkeys(want), key=FEEDS.index)      # priority order
    if not _start(want):
        return JSONResponse({"error": "a run is already in progress"}, status_code=409)
    return {"ok": True, "feeds": want}


@app.on_event("startup")
def _auto():
    if AUTO:
        def kickoff():
            time.sleep(AUTO_DELAY_S)              # let the container settle
            if _start(AUTO_FEEDS):
                _log(f"auto-run started: {','.join(AUTO_FEEDS)} "
                     f"(delay {AUTO_DELAY_S:.0f}s after boot)")
        threading.Thread(target=kickoff, daemon=True).start()

    # self-scheduler: external cron (GitHub Actions ~2.5-3 h effective, local
    # task only while the desktop app is open) can't guarantee hourly cadence,
    # so as long as this container is awake (fleet keep-alive ring pings it)
    # the light feeds run themselves at :58 — right after NCEP posts Pass1.
    if os.environ.get("UPDATER_HOURLY", "1") == "1":
        def hourly():
            while True:
                into = time.time() % 3600         # seconds into the hour
                target = 58 * 60                  # fire at :58
                wait = (target - into) if into < target else (3600 - into + target)
                time.sleep(max(30, wait))
                # only dedup back-to-back runs (e.g. right after a boot auto-run):
                # an external trigger mid-hour must NOT suppress the :58 run, or a
                # new Pass1 hour posted at :50 would wait a whole extra hour.
                fin = _state["finished"]
                recent = False
                if fin:
                    try:
                        t = datetime.fromisoformat(fin)
                        recent = (datetime.now(timezone.utc) - t).total_seconds() < 10 * 60
                    except ValueError:
                        pass
                # ...and only when that run actually did the hourly feeds: the
                # alarm's obs-only POST (feeds=mrms_recent) at :52 suppressed the
                # :58 nowcast and lost the 2026-10-03 14Z issue.
                if recent and not set(AUTO_FEEDS) <= set(_state.get("last_feeds") or []):
                    recent = False
                if not _state["running"] and not recent and _start(AUTO_FEEDS):
                    _log(f"hourly self-run started: {','.join(AUTO_FEEDS)}")
        threading.Thread(target=hourly, daemon=True).start()
