"""
Extra input groups for the evolved strategies (2026-11-13, user: "do them all ... add movements of the other zodiac planets ... everything
has to be reproducible in future retrains and new assets"). Three groups next to the 230 price / Fibonacci inputs, by column prefix:

  ast_  astral, following the user's study E:/GitHub/astro_trading_prediction (app_v2.py): tropical geocentric positions at 12:00 UTC
        of the calendar day (Swiss Ephemeris; its built-in Moshier model, so no ephemeris file and the same numbers on any machine
        with the same pyswisseph), for Sun, Moon, Mercury, Venus, Mars, Jupiter, Saturn, Uranus, Neptune, Pluto and the mean lunar
        node: zodiac position (sin / cos of the longitude), speed, retrograde, nearness of a station (turning retrograde / direct),
        declination and out-of-bounds (|declination| > 23.45), the Moon's phase and distance, the eclipse season (Sun to node), the
        study's five high-priority pairs (Jupiter-Uranus, Saturn-Uranus, Sun-Neptune, Venus-Pluto, Mars-Uranus) as hard-aspect
        closeness cos(4 x separation) (1 at 0 / 90 / 180 degrees), Raymond Merriman's solar-lunar reversal combinations, and the
        study's Cosmic Energy Index (Bradley / Merriman weights: hard aspects 0 / 90 / 180 with a 3 degree orb on their exact day,
        outer-outer 10, inner-outer 6, other 4; stations 9 (Venus, Mars, Jupiter, Saturn, Uranus, Neptune) or 5; out-of-bounds
        ingress 8; Sun's cardinal ingress 7; raw and 3-day smoothed).
        Planet positions are fixed in advance, so these inputs cannot look ahead (a station is known before it happens).
  cal_  calendar: day of week, month, day of month, days to the month end, turn of the month, days to / since a US federal holiday,
        quarter end, January, May-October, the 4-year US presidential cycle.
  xm_   other markets: 5-, 21- and 63-day log return and distance from the 200-day average of SP500, US10Y, EUR_USD, GOLD, BTC and
        WTOIL, from their last bar dated STRICTLY BEFORE the row's date (a bar of the same date may close later in the day than the
        asset's own bar: never used).

extra_frame(asset, dates) gives all three groups for the asset's dates; scripts/research/evo/prep_evo_data.feature_frame joins it,
so the research datasets and the app's daily reading are built by this one function. Which groups an asset's strategy may use is
in models/evo/input_groups.json (decided by the group test, scripts/research/evo/run_evo_groups_test.m); a strategy file lists its
input names, so the app computes exactly what it was trained on.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("OmniKNN-EvoExtra")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "matlab_engine" / "data"
CACHE_DIR = ROOT / "data_cache"           # evo_astro_daily_<stamp>.parquet: derived, git-ignored, rebuilt when the stamp changes
GROUPS = ("ast", "cal", "xm")
ASTRO_VERSION = "1"            # bump when the astral inputs change: the disk cache is rebuilt

BODIES = ("sun", "moon", "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "node")
WANDERERS = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto")     # retrograde / stations
DECL = ("sun", "moon", "mercury", "venus", "mars")
OOB = ("moon", "mercury", "venus", "mars")
INNER = ("sun", "mercury", "venus", "mars")
OUTER = ("jupiter", "saturn", "uranus", "neptune", "pluto")
PAIRS = (("jupiter", "uranus"), ("saturn", "uranus"), ("sun", "neptune"), ("venus", "pluto"), ("mars", "uranus"))
XM_REFS = ("SP500", "US10Y", "EUR_USD", "GOLD", "BTC", "WTOIL")


def _swe_codes() -> Dict[str, int]:
    import swisseph as swe
    return {"sun": swe.SUN, "moon": swe.MOON, "mercury": swe.MERCURY, "venus": swe.VENUS, "mars": swe.MARS, "jupiter": swe.JUPITER,
            "saturn": swe.SATURN, "uranus": swe.URANUS, "neptune": swe.NEPTUNE, "pluto": swe.PLUTO, "node": swe.MEAN_NODE}


def _ephemeris(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Raw daily positions at 12:00 UTC: longitude, speed, distance; declination for DECL bodies."""
    import swisseph as swe
    fl = swe.FLG_MOSEPH | swe.FLG_SPEED
    codes = _swe_codes()
    out: Dict[str, np.ndarray] = {}
    n = len(days)
    for b in BODIES:
        for k in ("lon", "spd", "dist"):
            out[f"{b}_{k}"] = np.empty(n)
        if b in DECL:
            out[f"{b}_decl"] = np.empty(n)
    for i, d in enumerate(days):
        jd = swe.julday(d.year, d.month, d.day, 12.0)
        for b in BODIES:
            xx = swe.calc_ut(jd, codes[b], fl)[0]
            out[f"{b}_lon"][i], out[f"{b}_spd"][i], out[f"{b}_dist"][i] = xx[0] % 360.0, xx[3], xx[2]
            if b in DECL:
                out[f"{b}_decl"][i] = swe.calc_ut(jd, codes[b], fl | swe.FLG_EQUATORIAL)[0][1]
    return pd.DataFrame(out, index=days)


def _sep(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a - b) % 360.0
    return np.minimum(d, 360.0 - d)


def _exact_days(dev: np.ndarray, orb: float = 3.0) -> np.ndarray:
    """Days of exactness: within each contiguous run of days inside the orb, the day of the smallest deviation (the study's rule)."""
    inside = dev <= orb
    out = np.zeros(len(dev), bool)
    i = 0
    while i < len(dev):
        if inside[i]:
            j = i
            while j + 1 < len(dev) and inside[j + 1]:
                j += 1
            out[i + int(np.argmin(dev[i:j + 1]))] = True
            i = j + 1
        else:
            i += 1
    return out


def _astro_features(e: pd.DataFrame) -> pd.DataFrame:
    f: Dict[str, np.ndarray] = {}
    for b in BODIES:
        rad = np.deg2rad(e[f"{b}_lon"].to_numpy())
        f[f"ast_{b}_lon_sin"], f[f"ast_{b}_lon_cos"] = np.sin(rad), np.cos(rad)
        f[f"ast_{b}_speed"] = e[f"{b}_spd"].to_numpy()
    for b in WANDERERS:
        spd = e[f"{b}_spd"].to_numpy()
        f[f"ast_{b}_retro"] = (spd < 0).astype(float)
        st = np.flatnonzero(np.sign(spd[1:]) != np.sign(spd[:-1])) + 1             # first day on the new side
        idx = np.arange(len(spd))
        if len(st):
            k = np.searchsorted(st, idx)
            near = np.minimum(np.abs(st[np.minimum(k, len(st) - 1)] - idx), np.abs(idx - st[np.maximum(k - 1, 0)])).astype(float)
        else:
            near = np.full(len(spd), 999.0)
        f[f"ast_{b}_station"] = np.exp(-near / 5.0)                                  # 1 on a station day, ~0.37 five days away
    for b in DECL:
        f[f"ast_{b}_decl"] = e[f"{b}_decl"].to_numpy()
    for b in OOB:
        f[f"ast_{b}_oob"] = (np.abs(e[f"{b}_decl"].to_numpy()) > 23.45).astype(float)
    ph = np.deg2rad((e["moon_lon"] - e["sun_lon"]).to_numpy() % 360.0)
    f["ast_moon_phase_sin"], f["ast_moon_phase_cos"] = np.sin(ph), np.cos(ph)              # cos = 1 new moon, -1 full moon
    f["ast_moon_dist"] = e["moon_dist"].to_numpy()
    nd = np.deg2rad((e["sun_lon"] - e["node_lon"]).to_numpy() % 360.0)
    f["ast_eclipse_sin"], f["ast_eclipse_cos"] = np.sin(nd), np.cos(nd)                      # |cos| = 1 in eclipse season
    for a, b in PAIRS:
        f[f"ast_pair_{a}_{b}"] = np.cos(np.deg2rad(4.0 * _sep(e[f"{a}_lon"].to_numpy(), e[f"{b}_lon"].to_numpy())))
    sun_sign = (e["sun_lon"].to_numpy() // 30).astype(int)
    moon_sign = (e["moon_lon"].to_numpy() // 30).astype(int)
    slr = ((sun_sign == 0) & np.isin(moon_sign, [7, 10])) | ((sun_sign == 1) & np.isin(moon_sign, [7, 9, 0, 11])) | \
          ((sun_sign == 2) & np.isin(moon_sign, [10, 11]))
    f["ast_solar_lunar"] = slr.astype(float)
    # Cosmic Energy Index (the study's calculate_cosmic_energy_index, Moon left out of aspects and stations as there)
    cei = np.zeros(len(e))
    planets = ("sun",) + WANDERERS
    for i, a in enumerate(planets):
        for b in planets[i + 1:]:
            s = _sep(e[f"{a}_lon"].to_numpy(), e[f"{b}_lon"].to_numpy())
            w = 10.0 if (a in OUTER and b in OUTER) else 6.0 if ((a in INNER) != (b in INNER)) else 4.0
            for ang in (0.0, 90.0, 180.0):
                cei += w * _exact_days(np.abs(s - ang))
    for b in WANDERERS:
        spd = e[f"{b}_spd"].to_numpy()
        st = np.zeros(len(spd), bool)
        st[1:] = np.sign(spd[1:]) != np.sign(spd[:-1])
        cei += (9.0 if b in ("venus", "mars", "jupiter", "saturn", "uranus", "neptune") else 5.0) * st
    for b in OOB:
        o = np.abs(e[f"{b}_decl"].to_numpy()) > 23.45
        ing = np.zeros(len(o), bool)
        ing[1:] = o[1:] & ~o[:-1]
        cei += 8.0 * ing
    ingress = np.zeros(len(e), bool)
    ingress[1:] = (sun_sign[1:] != sun_sign[:-1]) & np.isin(sun_sign[1:], [0, 3, 6, 9])
    cei += 7.0 * ingress
    f["ast_cei"] = cei
    f["ast_cei_smooth"] = pd.Series(cei).rolling(3, center=True, min_periods=1).mean().to_numpy()   # known in advance: no look-ahead
    return pd.DataFrame(f, index=e.index)


def _cache_path() -> Path:
    import swisseph as swe
    return CACHE_DIR / f"evo_astro_daily_v{ASTRO_VERSION}_swe{swe.version}.parquet"


@functools.lru_cache(maxsize=2)
def _astro_cached(start: str, end: str) -> pd.DataFrame:
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    path = _cache_path()
    if path.exists():
        try:
            df = pd.read_parquet(path)
            if len(df) and df.index.min() <= s and df.index.max() >= e:
                return df
            s, e = min(s, df.index.min()), max(e, df.index.max())
        except Exception as ex:
            logger.warning(f"astral input cache unreadable, rebuilding ({ex})")
    # stations and the CEI's exact days need neighbours: computed with 120 days on both sides, the asked span kept
    days = pd.date_range(s - pd.Timedelta(days=120), e + pd.Timedelta(days=120), freq="D")
    feat = _astro_features(_ephemeris(days)).loc[s:e]
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        feat.to_parquet(path)
    except Exception as ex:
        logger.warning(f"astral input cache not written ({ex})")
    return feat


def astro_frame(dates: Iterable[str]) -> pd.DataFrame:
    """ast_* by 'YYYY-MM-DD' for the given dates (a calendar span from 1900 to 2100 is computed once and cached on disk)."""
    idx = pd.to_datetime(pd.Index([str(d)[:10] for d in dates]))
    start = min(idx.min(), pd.Timestamp("1900-01-01")).strftime("%Y-%m-%d")
    end = max(idx.max(), pd.Timestamp("2100-12-31")).strftime("%Y-%m-%d")
    full = _astro_cached(start, end)
    out = full.reindex(idx)
    out.index = idx.strftime("%Y-%m-%d")
    return out


def calendar_frame(dates: Iterable[str]) -> pd.DataFrame:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    idx = pd.to_datetime(pd.Index([str(d)[:10] for d in dates]))
    hol = USFederalHolidayCalendar().holidays(start=idx.min() - pd.Timedelta(days=40), end=idx.max() + pd.Timedelta(days=40))
    h = hol.values.astype("datetime64[D]").astype(np.int64)
    dn = idx.values.astype("datetime64[D]").astype(np.int64)
    pos = np.searchsorted(h, dn)                                          # holidays fixed in advance: no look-ahead
    nxt = np.where(pos < len(h), h[np.minimum(pos, len(h) - 1)] - dn, 99)
    prv = np.where(pos > 0, dn - h[np.maximum(pos - 1, 0)], 99)
    month_end = (idx + pd.offsets.MonthEnd(0))
    to_me = (month_end - idx).days.to_numpy()
    dow = idx.dayofweek.to_numpy()
    mon = idx.month.to_numpy()
    f = {
        "cal_dow_sin": np.sin(2 * np.pi * dow / 7), "cal_dow_cos": np.cos(2 * np.pi * dow / 7),
        "cal_month_sin": np.sin(2 * np.pi * (mon - 1) / 12), "cal_month_cos": np.cos(2 * np.pi * (mon - 1) / 12),
        "cal_dom": idx.day.to_numpy() / 31.0, "cal_to_month_end": to_me / 31.0,
        "cal_turn_of_month": ((idx.day.to_numpy() <= 3) | (to_me <= 2)).astype(float),
        "cal_to_holiday": np.minimum(nxt, 10) / 10.0, "cal_since_holiday": np.minimum(prv, 10) / 10.0,
        "cal_quarter_end": (np.isin(mon, [3, 6, 9, 12]) & (to_me <= 5)).astype(float),
        "cal_january": (mon == 1).astype(float), "cal_may_oct": ((mon >= 5) & (mon <= 10)).astype(float),
        "cal_pres_sin": np.sin(2 * np.pi * (idx.year.to_numpy() % 4) / 4), "cal_pres_cos": np.cos(2 * np.pi * (idx.year.to_numpy() % 4) / 4),
    }
    return pd.DataFrame(f, index=idx.strftime("%Y-%m-%d"))


def _ref_series(ref: str, data_dir: Path) -> Optional[pd.DataFrame]:
    p = data_dir / f"{ref}_1d.csv"
    if not p.exists():
        return None
    px = pd.read_csv(p, usecols=["Date", "Close"])
    px["d"] = pd.to_datetime(px["Date"].astype(str).str[:10])
    px = px.dropna(subset=["Close"]).drop_duplicates("d", keep="last").sort_values("d").set_index("d")["Close"].astype(float)
    lc = np.log(px.clip(lower=1e-9))
    return pd.DataFrame({f"xm_{ref.lower()}_r5": lc.diff(5), f"xm_{ref.lower()}_r21": lc.diff(21), f"xm_{ref.lower()}_r63": lc.diff(63),
                         f"xm_{ref.lower()}_trend": lc - np.log(px.rolling(200, min_periods=150).mean())})


def cross_frame(dates: Iterable[str], data_dir: Optional[Path] = None, today: Optional[str] = None) -> pd.DataFrame:
    """xm_* by date: each reference market's values from its last bar dated strictly before the row's date. A bar dated today or
    later is never used (it may still be forming)."""
    data_dir = Path(data_dir or DATA_DIR)
    idx = pd.to_datetime(pd.Index([str(d)[:10] for d in dates]))
    left = pd.DataFrame({"d": idx}).sort_values("d")
    out = pd.DataFrame(index=idx)
    cut = pd.Timestamp(today) if today else None
    for ref in XM_REFS:
        r = _ref_series(ref, data_dir)
        cols = [f"xm_{ref.lower()}_{k}" for k in ("r5", "r21", "r63", "trend")]
        if r is None:
            for c in cols:
                out[c] = np.nan
            continue
        if cut is not None:
            r = r[r.index < cut]
        m = pd.merge_asof(left, r.reset_index().rename(columns={"index": "d"}).sort_values("d"), on="d",
                          allow_exact_matches=False, direction="backward")
        m.index = m["d"]
        out[cols] = m[cols].reindex(idx).to_numpy()
    out.index = idx.strftime("%Y-%m-%d")
    return out


def extra_frame(asset: str, dates: Iterable[str], groups: Iterable[str] = GROUPS, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """The extra inputs of `groups` for the asset's dates (index 'YYYY-MM-DD'). The same for every asset except that xm_ never
    reads a bar of the row's own date."""
    dates = [str(d)[:10] for d in dates]
    parts: List[pd.DataFrame] = []
    g = set(groups)
    if "ast" in g:
        parts.append(astro_frame(dates))
    if "cal" in g:
        parts.append(calendar_frame(dates))
    if "xm" in g:
        parts.append(cross_frame(dates, data_dir))
    if not parts:
        return pd.DataFrame(index=dates)
    out = pd.concat(parts, axis=1)
    out = out[~out.index.duplicated(keep="last")]
    return out


def check(cut_days: int = 400) -> bool:
    """Reproducible and causal: the astral inputs computed twice (cache and fresh) are equal; xm_ is unchanged on every shared date
    when the reference markets' last `cut_days` bars are removed; calendar is a function of the date."""
    ok = True
    days = pd.date_range("2000-01-01", "2026-12-31", freq="D").strftime("%Y-%m-%d")
    a = astro_frame(days)
    fresh = _astro_features(_ephemeris(pd.date_range("1999-09-01", "2027-04-30", freq="D"))).loc["2000-01-01":"2026-12-31"]
    fresh.index = fresh.index.strftime("%Y-%m-%d")
    gap = float((a - fresh[a.columns]).abs().max().max())
    print(f"astral: {a.shape[1]} inputs, cached vs fresh largest difference {gap:.2e}")
    ok &= gap < 1e-6
    import tempfile
    import shutil
    with tempfile.TemporaryDirectory() as tmp:
        for ref in XM_REFS:
            src = DATA_DIR / f"{ref}_1d.csv"
            if src.exists():
                px = pd.read_csv(src)
                px.iloc[:-cut_days].to_csv(Path(tmp) / src.name, index=False)
        full = cross_frame(days, DATA_DIR)
        part = cross_frame(days, Path(tmp))
        last = min(pd.read_csv(Path(tmp) / f"{r}_1d.csv", usecols=["Date"])["Date"].astype(str).str[:10].max() for r in XM_REFS
                   if (Path(tmp) / f"{r}_1d.csv").exists())
        shared = [d for d in days if d <= last]
        g2 = float((full.loc[shared] - part.loc[shared]).abs().max().max())
        same_nan = bool((full.loc[shared].isna() == part.loc[shared].isna()).all().all())
        print(f"other markets: {full.shape[1]} inputs, largest change on {len(shared)} shared days after cutting {cut_days} bars "
              f"= {g2:.2e}, same gaps {same_nan}")
        ok &= g2 < 1e-12 and same_nan
        shutil.rmtree(tmp, ignore_errors=True)
    c = calendar_frame(days)
    print(f"calendar: {c.shape[1]} inputs")
    return bool(ok)


if __name__ == "__main__":
    import sys
    sys.exit(0 if check() else 1)
