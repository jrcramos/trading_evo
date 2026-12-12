"""
The header's NYSE pill follows the 23/5 session (NYSE Arca, from Sunday 2026-12-06 9:00 PM ET): a session runs from 9:00 PM ET
on the evening before its trade date to 8:00 PM ET (5:00 PM on early-close days), with an 8:00-9:00 PM ET break; the core
session stays 9:30 AM - 4:00 PM ET. Runs getNyseMarketStatus of web/js/app/01_core.js in Node at fixed instants.
Skipped when Node.js is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

CORE_JS = Path(__file__).resolve().parent.parent / "web" / "js" / "app" / "01_core.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

# (UTC instant, phase, trade date, pill class, tag, countdown prefix, countdown)
CASES = [
    # an ordinary Thursday, EST (UTC-5)
    ("2026-12-10T08:00:00Z", "overnight", "2026-12-10", "is-extended", "OVERNIGHT", "Core opens in", "6h 30m 0s"),
    ("2026-12-10T10:00:00Z", "pre", "2026-12-10", "is-extended", "PRE-MKT", "Core opens in", "4h 30m 0s"),
    ("2026-12-10T15:00:00Z", "core", "2026-12-10", "is-open", "", "Closes in", "6h 0m 0s"),
    ("2026-12-10T22:00:00Z", "after", "2026-12-10", "is-extended", "AFTER-HRS", "Break in", "3h 0m 0s"),
    # Thu 8:30 PM ET: the daily break; Thu 9:30 PM ET already trades for Friday's trade date
    ("2026-12-11T01:30:00Z", "closed", "2026-12-11", "is-closed", "BREAK", "Opens in", "30m 0s"),
    ("2026-12-11T02:30:00Z", "overnight", "2026-12-11", "is-extended", "OVERNIGHT", "Core opens in", "12h 0m 0s"),
    # Friday after-hours ends the week at 8:00 PM ET; next open Sunday 9:00 PM ET
    ("2026-12-11T22:00:00Z", "after", "2026-12-11", "is-extended", "AFTER-HRS", "Closes in", "3h 0m 0s"),
    ("2026-12-12T02:00:00Z", "closed", "2026-12-14", "is-closed", "WKND", "Opens in", "2d 0h 0m 0s"),
    ("2026-12-13T23:00:00Z", "closed", "2026-12-14", "is-closed", "WKND", "Opens in", "3h 0m 0s"),
    ("2026-12-14T02:30:00Z", "overnight", "2026-12-14", "is-extended", "OVERNIGHT", "Core opens in", "12h 0m 0s"),
    # Christmas Eve early close (core to 1:00 PM, session to 5:00 PM), then closed through Sunday 2026-12-27 9:00 PM ET
    ("2026-12-24T17:30:00Z", "core", "2026-12-24", "is-open", "EARLY 1PM", "Closes in", "30m 0s"),
    ("2026-12-24T20:00:00Z", "after", "2026-12-24", "is-extended", "AFTER-HRS", "Closes in", "2h 0m 0s"),
    ("2026-12-24T23:00:00Z", "closed", "2026-12-28", "is-closed", "HOLIDAY", "Opens in", "3d 3h 0m 0s"),
    ("2026-12-25T15:00:00Z", "closed", "2026-12-28", "is-closed", "HOLIDAY", "Opens in", "2d 11h 0m 0s"),
    ("2026-12-26T15:00:00Z", "closed", "2026-12-28", "is-closed", "WKND", "Opens in", "1d 11h 0m 0s"),
    # Thanksgiving: no session carries Thursday's trade date; Friday's opens Thursday 9:00 PM ET
    ("2026-11-25T22:00:00Z", "after", "2026-11-25", "is-extended", "AFTER-HRS", "Closes in", "3h 0m 0s"),
    ("2026-11-26T01:30:00Z", "closed", "2026-11-27", "is-closed", "HOLIDAY", "Opens in", "1d 0h 30m 0s"),
    ("2026-11-27T02:30:00Z", "overnight", "2026-11-27", "is-extended", "OVERNIGHT", "Core opens in", "12h 0m 0s"),
    # Monday holiday (MLK 2027-01-18): closed from Friday 8:00 PM to Monday 9:00 PM ET
    ("2027-01-18T02:30:00Z", "closed", "2027-01-19", "is-closed", "WKND", "Opens in", "23h 30m 0s"),
    ("2027-01-18T22:00:00Z", "closed", "2027-01-19", "is-closed", "HOLIDAY", "Opens in", "4h 0m 0s"),
    ("2027-01-19T02:30:00Z", "overnight", "2027-01-19", "is-extended", "OVERNIGHT", "Core opens in", "12h 0m 0s"),
    # daylight saving starts Sunday 2027-03-14 (EDT, UTC-4): Sunday 9:00 PM EDT is 01:00 UTC
    ("2027-03-15T00:30:00Z", "closed", "2027-03-15", "is-closed", "WKND", "Opens in", "30m 0s"),
    ("2027-03-15T01:30:00Z", "overnight", "2027-03-15", "is-extended", "OVERNIGHT", "Core opens in", "12h 0m 0s"),
    ("2027-03-15T13:30:00Z", "core", "2027-03-15", "is-open", "", "Closes in", "6h 30m 0s"),
    # daylight saving ends Sunday 2027-11-07 (EST again): Sunday 9:00 PM EST is 02:00 UTC
    ("2027-11-08T01:30:00Z", "closed", "2027-11-08", "is-closed", "WKND", "Opens in", "30m 0s"),
    ("2027-11-08T02:00:00Z", "overnight", "2027-11-08", "is-extended", "OVERNIGHT", "Core opens in", "12h 30m 0s"),
]

_RUNNER = r"""
const fs = require('fs');
const vm = require('vm');
const [srcPath, instantsJson] = process.argv.slice(-2);
const src = fs.readFileSync(srcPath, 'utf8');
const a = src.indexOf('// --- UTC Live Clock & NYSE');
const b = src.indexOf('window.getNyseMarketStatus');
if (a < 0 || b < 0) throw new Error('NYSE block not found in 01_core.js');
const ctx = vm.createContext({ Intl, Date, Math, Number, Set });
vm.runInContext(src.slice(a, b) + '\nthis.getNyseMarketStatus = getNyseMarketStatus;', ctx);
const out = JSON.parse(instantsJson).map(iso => ctx.getNyseMarketStatus(new Date(iso)));
process.stdout.write(JSON.stringify(out));
"""


def _run(instants):
    res = subprocess.run([NODE, "-e", _RUNNER, str(CORE_JS), json.dumps(instants)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def test_session_phases_follow_23x5():
    got = _run([c[0] for c in CASES])
    bad = []
    for case, st in zip(CASES, got):
        iso, phase, trade_date, pill, tag, prefix, countdown = case
        seen = (st["phase"], st["tradeDate"], st["pillClass"], st["sessionTag"], st["countdownPrefix"], st["countdownDisplay"])
        if seen != (phase, trade_date, pill, tag, prefix, countdown):
            bad.append(f"{iso}: expected {(phase, trade_date, pill, tag, prefix, countdown)}, got {seen}")
    assert not bad, "\n".join(bad)


def test_core_session_is_the_only_open_state_and_tooltip_names_trade_date():
    st_core, st_night = _run(["2026-12-10T15:00:00Z", "2026-12-11T02:30:00Z"])
    assert st_core["isOpen"] and st_core["stateLabel"] == "NYSE OPEN"
    assert st_core["countdownIso"] == "PT6H0M0S"
    assert not st_night["isOpen"] and st_night["stateLabel"] == "NYSE ARCA"
    # 9:30 PM ET Thursday trades for Friday's trade date
    assert "Session trade date: Fri, Dec 11" in st_night["tooltip"]
    assert "NYSE Arca 23/5" in st_night["tooltip"]
