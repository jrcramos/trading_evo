# Research script (2026-10-02 exotic round, lane B, idea 5): calendar / event-time features that are KNOWABLE IN ADVANCE.
#   FOMC   scheduled meetings from the Federal Reserve's own calendar pages (decision day = last day of the meeting); unscheduled meetings, conference calls and
#          notation votes are EXCLUDED (they were not known in advance); the cancelled 2020-03-17/18 meeting was scheduled, so it is kept.
#   OPEX   monthly option expiry = third Friday of the month (a pure calendar rule); quad witching = the third Friday of Mar/Jun/Sep/Dec.
#   CPI    the BLS schedule was unreachable (HTTP 403), so CPI is a PROXY window: calendar days 10-16 of every month (the release has fallen in that window in
#          nearly every month). Jobs report proxy: first Friday of the month.
#   MONTH  month-end / turn-of-month from the calendar, seasonality = month of year and day of month.
#   HALVING bitcoin halving dates (block-height schedule: 2012-11-28, 2016-07-09, 2020-05-11, 2024-04-20); the phase is used for the two crypto assets only.
import re, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

EVD = Path(__file__).resolve().parents[1] / "_work" / "exotic" / "events"
EVD.mkdir(parents=True, exist_ok=True)
MON = {m: i + 1 for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])}
HALVINGS = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"])
CRYPTO = {"BTC", "ETH"}


def _get(u):
    return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=40).read().decode("utf-8", "ignore")


def _parse_heading(h, year):
    """'January 27-28 Meeting - 2015' / 'July 31-August 1  Meeting - 2012' / 'Jan/Feb 31-1 Meeting - 2017' -> decision date, or None for unscheduled events."""
    low = h.lower()
    if "unscheduled" in low or "notation" in low or "conference call" in low or "meeting" not in low:
        return None
    body = re.sub(r"\(cancelled\)", "", h.split("Meeting")[0], flags=re.I).strip()
    m = re.match(r"([A-Za-z]+)(?:/([A-Za-z]+))?\s+(\d+)(?:-(?:([A-Za-z]+)\s*)?(\d+))?", body)
    if not m:
        return None
    mon1, mon2, d1, mon3, d2 = m.groups()
    def mi(x):
        for k, v in MON.items():
            if k.lower().startswith(x.lower()[:3]):
                return v
    if d2 is None:
        return pd.Timestamp(year, mi(mon1), int(d1))
    if mon3:
        return pd.Timestamp(year, mi(mon3), int(d2))
    if mon2:
        return pd.Timestamp(year, mi(mon2), int(d2))
    return pd.Timestamp(year, mi(mon1), int(d2))


def fomc_dates():
    p = EVD / "fomc_scheduled.csv"
    if p.exists():
        return pd.to_datetime(pd.read_csv(p)["date"])
    out = []
    for y in range(2000, 2021):
        s = _get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm")
        for h in re.findall(r"<h5[^>]*>(.*?)</h5>", s):
            dd = _parse_heading(re.sub("<.*?>", "", h).strip(), y)
            if dd is not None:
                out.append(dd)
    s = _get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    for blk in re.split(r"<h4[^>]*>", s)[1:]:
        m = re.match(r"\s*<a[^>]*>(\d{4}) FOMC Meetings", blk) or re.match(r"\s*(\d{4}) FOMC Meetings", blk)
        if not m:
            continue
        y = int(m.group(1))
        for mon, dd in re.findall(r'fomc-meeting__month[^>]*><strong>([A-Za-z/]+)</strong>.*?fomc-meeting__date[^>]*>\s*([^<]+?)\s*</div>', blk, flags=re.S):
            dd = dd.replace("*", "").strip()
            mm = re.match(r"(\d+)(?:-(\d+))?", dd)
            if not mm:
                continue
            mons = mon.split("/")
            last_mon = mons[-1]
            day = int(mm.group(2) or mm.group(1))
            out.append(pd.Timestamp(y, MON[[k for k in MON if k.startswith(last_mon[:3])][0]], day))
    # two entries on the Fed pages are not scheduled meetings (a Sep-15-2003 duplicate of the Sep-16 meeting, and the Aug-22-2025 Jackson Hole speech)
    ds = pd.DatetimeIndex(sorted(set(out) - {pd.Timestamp("2003-09-15"), pd.Timestamp("2025-08-22")}))
    pd.DataFrame({"date": ds}).to_csv(p, index=False)
    return ds


def third_fridays(start="2000-01-01", end="2028-12-31"):
    out = []
    for p in pd.period_range(start, end, freq="M"):
        d = pd.Timestamp(p.year, p.month, 1)
        first_fri = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
        out.append(first_fri + pd.Timedelta(days=14))
    return pd.DatetimeIndex(out)


def calendar_features(dates: pd.DatetimeIndex, asset_is_crypto: np.ndarray, horizon_days=30):
    """Features of the CALENDAR position of each date t, using only schedules that are published/known before t. Returns a DataFrame (index = positions)."""
    dt = pd.DatetimeIndex(dates)
    fomc = fomc_dates().values.astype("datetime64[D]")
    opex = third_fridays().values.astype("datetime64[D]")
    d = dt.values.astype("datetime64[D]")
    def nxt(arr, x):
        i = np.searchsorted(arr, x, side="right")             # strictly after x
        return np.where(i < len(arr), (arr[np.minimum(i, len(arr) - 1)] - x).astype(int), 99)
    def prv(arr, x):
        i = np.searchsorted(arr, x, side="right") - 1         # on or before x
        return np.where(i >= 0, (x - arr[np.maximum(i, 0)]).astype(int), 99)
    def count_in(arr, x, h):
        return np.searchsorted(arr, x + h, side="right") - np.searchsorted(arr, x, side="right")
    quad = opex[np.isin(pd.DatetimeIndex(opex).month, [3, 6, 9, 12])]
    f = {}
    dom = dt.day.values; dim = dt.days_in_month.values
    f["dom_sin"] = np.sin(2 * np.pi * (dom - 1) / dim); f["dom_cos"] = np.cos(2 * np.pi * (dom - 1) / dim)
    f["moy_sin"] = np.sin(2 * np.pi * (dt.month.values - 1 + (dom - 1) / dim) / 12); f["moy_cos"] = np.cos(2 * np.pi * (dt.month.values - 1 + (dom - 1) / dim) / 12)
    f["d_fomc_next"] = np.minimum(nxt(fomc, d), 60) / 60.0
    f["d_fomc_prev"] = np.minimum(prv(fomc, d), 60) / 60.0
    f["n_fomc_win"] = count_in(fomc, d, np.timedelta64(horizon_days, "D")).astype(float)
    f["d_opex_next"] = np.minimum(nxt(opex, d), 35) / 35.0
    f["n_quad_win"] = count_in(quad, d, np.timedelta64(horizon_days, "D")).astype(float)
    cpi_start = np.where(dom <= 10, 10 - dom, (pd.DatetimeIndex(dt + pd.offsets.MonthBegin(1)).day.values - 1) + 10 + (dim - dom))
    cpi_start = np.where(dom <= 10, 10 - dom, dim - dom + 10)
    f["d_cpi_next"] = np.minimum(cpi_start, 35) / 35.0                          # days to the next 10th of the month (start of the CPI proxy window)
    bd_to_me = np.maximum(dim - dom, 0)
    f["d_month_end"] = np.minimum(bd_to_me, 31) / 31.0
    f["turn_of_month"] = ((dim - dom <= 2) | (dom <= 3)).astype(float)
    # bitcoin halving cycle (crypto only; others neutral = 0.5)
    ix = np.searchsorted(HALVINGS.values.astype("datetime64[D]"), d, side="right") - 1
    yrs = np.where(ix >= 0, (d - HALVINGS.values.astype("datetime64[D]")[np.maximum(ix, 0)]).astype(int) / 365.25, np.nan)
    ph = np.clip(yrs / 4.0, 0, 1)
    f["halving_phase"] = np.where(asset_is_crypto & np.isfinite(ph), ph, 0.5)
    f["halving_bucket"] = np.where(asset_is_crypto & np.isfinite(ph), np.minimum((ph * 4).astype(int), 3), -1).astype(float)
    return pd.DataFrame(f)


if __name__ == "__main__":
    ds = fomc_dates()
    print(len(ds), ds[:3], ds[-4:])
    print(pd.Series(ds.year).value_counts().sort_index().to_dict())
