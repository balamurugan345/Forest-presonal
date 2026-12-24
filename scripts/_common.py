"""Shared helpers for the download scripts."""
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "real"
UA = {"User-Agent": "forest-detective-hackathon/0.1"}


def fetch(url: str, dest: Path, quiet: bool = False, retries: int = 3) -> Path:
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            break
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    if not quiet:
        print(f"  ✓ {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}", flush=True)
    return dest


def get_json(url: str, retries: int = 3):
    import json
    import time

    req = urllib.request.Request(url, headers=UA)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def slug(name: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def die(msg: str):
    print(msg, file=sys.stderr)
    sys.exit(1)
