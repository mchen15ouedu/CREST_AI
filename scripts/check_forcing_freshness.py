"""Read-only freshness double-check for the CREST_demo data feeds.

All the feeds a run depends on are refreshed weekly by their own updaters
(update_temp_narr.py, update_mrms.py, update_pet.py, update_usgs_obs.py). This
script is the routine sanity check that those updaters are actually keeping up —
it downloads nothing to the store and writes nothing anywhere. It reports, for
each feed, the latest timestep actually available and how far behind "now" that
is, and flags anything that has fallen further behind than its updater's cadence
+ source lag should allow (i.e. a stalled updater):

  * MRMS precip  — newest member in the HF store (vincewin/CREST_data mrms tars)
  * PET          — newest member in the HF store (pet tars)
  * TEMP         — newest member in the HF store (temp tars; NARR-fed)
  * USGS gauge   — live reachability of NWIS instantaneous values

The forcing feeds bound the newest date a simulation can run: the runnable window
ends at min(MRMS, PET, TEMP). USGS is fetched live per run (hf_data/obs.py), so
its check is a reachability/lag probe against a few perennial gauges rather than a
store scan.

Run (needs the HF token file + net access):
    python scripts/check_forcing_freshness.py

Exit code 0 = everything within tolerance; 1 = at least one feed flagged STALE or
a probe failed. Tolerances allow for the weekly updater cadence plus each
source's own lag (MRMS/PET a day or two, NARR temp several weeks, USGS live);
tune with --mrms-days / --pet-days / --temp-days / --usgs-hours.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tarfile
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import truststore
truststore.inject_into_ssl()

HF_REPO = "vincewin/CREST_data"
TOKEN_PATH = r"C:\Users\chenm\Documents\EF5\CREST_token.txt"

# member-name -> timestamp patterns (NLDAS-heritage names AND generic ones the
# updaters write); mirrors hf_data.forcing_archive.VARS member/out formats
_MEMBER_PATS = {
    "mrms": [r"mrms_corr_(\d{10})\.pqf$", r"mrms_(\d{10})\.pqf$"],
    "pet":  [r"et(\d{8})\.bil\.pqf$", r"et(\d{8})\.pqf$"],
    "temp": [r"NLDAS_FORA0125_H\.A(\d{8})\.(\d{2})00\.", r"temp_(\d{10})\.pqf$"],
}
# NWIS gauges to probe for live reachability: perennial, widely-separated,
# rarely-offline USGS sites (San Saba TX, Cimarron OK, Potomac MD)
_USGS_PROBE = ["08144500", "07103700", "01646500"]


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# TEMP's source: NOAA PSL mirrors NARR 2-m air temperature as one yearly file
# that is appended weeks after the fact and at irregular intervals (the 2026
# file was written 2026-08-24 and still ended 2026-07-31 21z on 2026-09-15; the
# 2025 file got its last write on 2026-03-20). A calendar-lag limit therefore
# alarms on a store that is PERFECTLY caught up (2026-09-15: lag 45.8 d > 45).
# Instead, ask the source how far it goes — two tiny OPeNDAP requests (.dds for
# the time length, .ascii for the last value) — and call TEMP stale only when
# NARR has data we have not ingested.
NARR_DODS = "https://psl.noaa.gov/thredds/dodsC/Datasets/NARR/monolevel/air.2m.{year}.nc"


# Last successful probe, persisted across the hourly runs (each check is a
# fresh subprocess). PSL's THREDDS server has outages (seen 2026-09-19: failed
# on some hourly checks, fine on others); a remembered source end stays valid
# because the source only ever moves forward.
NARR_CACHE = os.environ.get(
    "NARR_SOURCE_CACHE",
    os.path.join(__import__("tempfile").gettempdir(), "narr_source_end.json"))


def _probe_narr(now: datetime):
    """(source_end, error) from PSL OPeNDAP, 3 attempts with backoff."""
    import re as _re
    import time as _time
    import urllib.request
    err = None
    for attempt in range(3):
        for year in (now.year, now.year - 1):   # January: last year's file
            base = NARR_DODS.format(year=year)
            try:
                dds = urllib.request.urlopen(base + ".dds", timeout=30).read().decode()
                n = int(_re.search(r"time\s*=\s*(\d+)", dds).group(1))
                asc = urllib.request.urlopen(f"{base}.ascii?time[{n - 1}:1:{n - 1}]",
                                             timeout=30).read().decode()
                hours = float(_re.findall(r"[-\d.]+", asc.rsplit("time", 1)[-1])[-1])
                return datetime(1800, 1, 1) + timedelta(hours=hours), None   # hours since 1800-1-1
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:80]}"
        _time.sleep((2, 6, 0)[attempt])
    return None, err


def narr_source_end(now: datetime):
    """(source_end, how) — how is 'live', 'cached <age>' or 'probe failed: <err>'
    (then source_end is None)."""
    import json as _json
    end, err = _probe_narr(now)
    if end is not None:
        try:
            with open(NARR_CACHE, "w") as fp:
                _json.dump({"end": end.isoformat(), "at": now.isoformat()}, fp)
        except OSError:
            pass
        return end, "live"
    try:
        with open(NARR_CACHE) as fp:
            c = _json.load(fp)
        at = datetime.fromisoformat(c["at"])
        return datetime.fromisoformat(c["end"]), f"cached {(now - at).total_seconds() / 3600:.0f} h ago"
    except Exception:
        return None, f"probe failed: {err}"


def _latest_member(names, var) -> datetime | None:
    """Newest timestep among a tar's member names, or None."""
    best = None
    for n in names:
        for p in _MEMBER_PATS[var]:
            m = re.search(p, n)
            if not m:
                continue
            g = "".join(m.groups())
            fmt = "%Y%m%d%H" if len(g) == 10 else "%Y%m%d"
            try:
                t = datetime.strptime(g, fmt)
            except ValueError:
                break
            if best is None or t > best:
                best = t
            break
    return best


def _list_folder(api, folder: str) -> list[str]:
    """Files under one folder: listing the whole dataset (~38k files) can 504."""
    return [x.path for x in api.list_repo_tree(HF_REPO, folder, repo_type="dataset",
                                               recursive=True) if hasattr(x, "size")]


def check_store_var(api, var: str) -> tuple[datetime | None, str | None]:
    """Latest available timestep for a store-backed forcing var (mrms/pet/temp).

    Lists its folder, picks the newest month tar, and (falling back to the newest
    year tar) reads the newest member inside it. Returns (latest, error)."""
    from huggingface_hub import hf_hub_download
    try:
        files = _list_folder(api, var)
    except Exception as e:
        return None, f"dataset listing failed: {e}"
    months = sorted(f for f in files
                    if re.match(rf"{var}/\d{{4}}/{var}_\d{{4}}_\d{{2}}\.tar$", f))
    years = sorted(f for f in files if re.match(rf"{var}/{var}_\d{{4}}\.tar$", f))
    candidates = ([months[-1]] if months else []) + ([years[-1]] if years else [])
    if not candidates:
        return None, "no month or year tar found in store"
    latest, err = None, None
    for path in candidates:            # newest month first; year tar as fallback
        try:
            local = hf_hub_download(HF_REPO, path, repo_type="dataset")
            with tarfile.open(local) as tf:
                latest = _latest_member(tf.getnames(), var)
            if latest is not None:
                return latest, None
        except Exception as e:
            err = f"{path}: {e}"
    return None, err or "no datable members in newest tar"


def store_month_gaps(api, var: str) -> list[str]:
    """Months with no month tar between the first and the newest month tar —
    a hole the newest-member check cannot see (TEMP 2026-08: PSL's 2026-10-07
    rewrite of the NARR year file has no August, September ingested past it)."""
    try:
        files = _list_folder(api, var)
    except Exception:
        return []
    have = sorted({(int(m.group(1)), int(m.group(2))) for f in files
                   for m in [re.match(rf"{var}/\d{{4}}/{var}_(\d{{4}})_(\d{{2}})\.tar$", f)]
                   if m})
    if len(have) < 2:
        return []
    gaps, (y, mo) = [], have[0]
    hs = set(have)
    while (y, mo) < have[-1]:
        if (y, mo) not in hs:
            gaps.append(f"{y}-{mo:02d}")
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return gaps


def check_mrms_recent(api) -> tuple[datetime | None, str | None]:
    """Newest loose Pass1 hour in mrms_recent/ (no download — names carry the
    timestamp). This is the nowcasting feed, refreshed every 6 h."""
    try:
        files = _list_folder(api, "mrms_recent")
    except Exception as e:
        return None, f"dataset listing failed: {e}"
    best = None
    for f in files:
        m = re.match(r"mrms_recent/mrms1h_pass1_(\d{10})\.pqf$", f)
        if not m:
            continue
        try:
            t = datetime.strptime(m.group(1), "%Y%m%d%H")
        except ValueError:
            continue
        if best is None or t > best:
            best = t
    if best is None:
        return None, "no mrms_recent/ members in store"
    return best, None


def check_usgs() -> tuple[datetime | None, str | None]:
    """Newest instantaneous-value timestamp across the probe gauges (live NWIS)."""
    try:
        from hf_data import obs
    except Exception as e:
        return None, f"cannot import obs: {e}"
    now = _now()
    latest, errs = None, []
    for site in _USGS_PROBE:
        s, err = None, None
        for k in range(3):                    # NWIS blips (503, bad gzip) are
            try:                              # minutes long: retry before FAILED
                s = obs.fetch_usgs_discharge(site, now - timedelta(days=2), now)
                err = None
                break
            except Exception as e:
                err = e
                if k < 2:
                    time.sleep((5, 15)[k])
        if err is not None:
            errs.append(f"{site}: {err}")
            continue
        if s and (latest is None or s[-1][0] > latest):
            latest = s[-1][0]
    if latest is None:
        return None, "; ".join(errs) or "no recent data from any probe gauge"
    return latest, None


def _report(label: str, latest, err, now, warn_after: timedelta,
            unit: str) -> bool:
    """Print one line; return True if OK (within tolerance and no error)."""
    if err and latest is None:
        print(f"  {label:12s} FAILED  — {err}")
        return False
    lag = now - latest
    amt = lag.total_seconds() / (3600 if unit == "h" else 86400)
    stale = lag > warn_after
    tag = "STALE " if stale else "ok    "
    print(f"  {label:12s} {tag} latest {latest:%Y-%m-%d %H:%M} UTC "
          f"(lag {amt:.1f} {unit})")
    return not stale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mrms-days", type=float, default=14)   # weekly cadence + a missed run
    ap.add_argument("--pet-days", type=float, default=14)
    ap.add_argument("--temp-days", type=float, default=45)   # fallback when the source probe fails
    ap.add_argument("--temp-source-gap-days", type=float, default=5)   # stale = NARR has > this much we lack
    ap.add_argument("--temp-hard-days", type=float, default=120)       # even caught-up: a dead source is news
    ap.add_argument("--usgs-hours", type=float, default=12)
    ap.add_argument("--recent-hours", type=float, default=4)   # hourly cadence + ~2 h source lag + margin
    args = ap.parse_args()

    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN") or (
        open(TOKEN_PATH).read().strip() if os.path.exists(TOKEN_PATH) else None)
    api = HfApi(token=tok)
    now = _now()
    print(f"Forcing/obs freshness check @ {now:%Y-%m-%d %H:%M} UTC")

    ok = True
    store_lat = {}
    for var, days in (("mrms", args.mrms_days), ("pet", args.pet_days)):
        latest, err = check_store_var(api, var)
        store_lat[var] = latest
        ok &= _report(var.upper(), latest, err, now, timedelta(days=days), "d")

    # TEMP: judged against its SOURCE, not the calendar (see narr_source_end)
    latest, err = check_store_var(api, "temp")
    store_lat["temp"] = latest
    src, how = narr_source_end(now) if latest is not None else (None, "")
    if latest is not None and src is not None:
        gap_d = (src - latest).total_seconds() / 86400.0
        lag_d = (now - latest).total_seconds() / 86400.0
        stale = gap_d > args.temp_source_gap_days or lag_d > args.temp_hard_days
        tag = "STALE " if stale else "ok    "
        why = (f"NARR source ends {src:%Y-%m-%d %H:%M} UTC"
               + ("" if how == "live" else f" ({how})") + " — "
               + (f"{gap_d:.1f} d not yet ingested" if gap_d > args.temp_source_gap_days
                  else "store caught up to the source"
                  if lag_d <= args.temp_hard_days
                  else f"source itself silent > {args.temp_hard_days:g} d"))
        # keep "(lag N d)" intact: the updater Space parses it for self-heal
        print(f"  {'TEMP':12s} {tag} latest {latest:%Y-%m-%d %H:%M} UTC "
              f"(lag {lag_d:.1f} d) · {why}")
        ok &= not stale
    elif latest is not None:
        # source unknown (probe down, nothing cached): never fall back to a
        # calendar limit that the source's own publish lag already exceeds —
        # only the hard limit can call TEMP stale until the probe recovers
        lag_d = (now - latest).total_seconds() / 86400.0
        stale = lag_d > args.temp_hard_days
        print(f"  {'TEMP':12s} {'STALE ' if stale else 'ok    '} latest "
              f"{latest:%Y-%m-%d %H:%M} UTC (lag {lag_d:.1f} d) · NARR {how}; "
              f"judged on the {args.temp_hard_days:g}-d hard limit only")
        ok &= not stale
    else:
        ok &= _report("TEMP", latest, err, now, timedelta(days=args.temp_days), "d")

    latest, err = check_mrms_recent(api)
    for var in ("mrms", "pet", "temp"):
        gaps = store_month_gaps(api, var)
        if gaps:                          # informational: no STALE/FAILED token
            print(f"  {var.upper() + ' gap':12s} note   month tar(s) absent: "
                  f"{', '.join(gaps)} (store has later data)")
    ok &= _report("MRMS recent", latest, err, now,
                  timedelta(hours=args.recent_hours), "h")

    latest, err = check_usgs()
    ok &= _report("USGS gauge", latest, err, now,
                  timedelta(hours=args.usgs_hours), "h")

    # the runnable simulation window ends where the FORCING feeds run out
    forcing = [t for t in store_lat.values() if t is not None]
    if forcing:
        end = min(forcing)
        limiter = min(store_lat, key=lambda v: store_lat[v] or now).upper() \
            if len(forcing) == 3 else "(partial)"
        print(f"  ------------\n  runnable window ends {end:%Y-%m-%d %H:%M} UTC "
              f"(bounded by {limiter})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
