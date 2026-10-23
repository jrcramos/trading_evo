"""Every web script must parse: one syntax error (an unescaped apostrophe in a string, 2026-10-23) stops the whole page from loading.

Checks web/js/**/*.js and the inline <script> blocks of web/index.html with `node --check`; skipped when Node.js is not installed."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _check(path: Path) -> str:
    res = subprocess.run([NODE, "--check", str(path)], capture_output=True, text=True, timeout=60)
    return "" if res.returncode == 0 else (res.stderr or res.stdout).strip()


@pytest.mark.parametrize("script", sorted(p.relative_to(WEB).as_posix() for p in (WEB / "js").rglob("*.js")))
def test_web_script_parses(script):
    err = _check(WEB / script)
    assert not err, f"{script} does not parse:\n{err}"


def test_inline_scripts_of_index_html_parse(tmp_path):
    html = (WEB / "index.html").read_text(encoding="utf-8")
    blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    assert blocks, "index.html has no inline script (the test would check nothing)"
    for i, code in enumerate(blocks):
        f = tmp_path / f"inline_{i}.js"
        f.write_text(code, encoding="utf-8")
        err = _check(f)
        assert not err, f"inline <script> #{i} of index.html does not parse:\n{err}"
