"""WP10 tools: bench_events and replay_events --synthetic run on CPU and produce sane output."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_bench() -> None:
    from tools.bench_events import run_bench
    r = run_bench(people=6, steps=300)
    assert r["people"] == 6 and r["places"] == 10 and len(r["behaviours"]) == 5, r["behaviours"]
    assert r["p50"] == r["p50"] and r["p95"] >= r["p50"] > 0
    assert not r["disabled"], r["disabled"]
    assert sum(r["counts"].values()) > 0


def test_replay_synthetic() -> None:
    from faceengine.config import Config
    from tools.replay_events import replay_synthetic, write_timeline
    cfg = Config()
    cfg.plugin_dir = ""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        out = Path(d) / "r.jsonl"
        rep = replay_synthetic(cfg, 40.0, out=out, echo=False)
        lines = out.read_text(encoding="utf-8").splitlines()
        assert lines and len(lines) == rep.writer.written
        evs = [json.loads(x) for x in lines]
        types = {e["type"] for e in evs}
        assert "person_entered_view" in types and "zone_entered" in types, types
        tl = write_timeline(rep, out, ["# t"])
        assert tl is not None and tl.read_text(encoding="utf-8").strip()
        assert rep.timeline.lines


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
