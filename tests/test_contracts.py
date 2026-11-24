"""WP0 contracts: config keys, plugin registry, credentials masking, event model, contexts, scene types, fakes.

    python tests/test_contracts.py
"""
from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from faceengine import plugins  # noqa: E402
from faceengine.config import Config  # noqa: E402
from faceengine.events.context import Analyser, FrameCtx, PersonCtx  # noqa: E402
from faceengine.events.model import (BUILTIN_EVENT_TYPES, CATEGORIES, EVENT_TYPES, Event, event_type,  # noqa: E402
                                     pkey_of, render_title)
from faceengine.plugins import ErrorBudget, Registry, load_user_plugins, parse_opts, resolve_params  # noqa: E402
from faceengine.redact import (RedactingFormatter, expand_source, has_credentials, mask_text, mask_url,  # noqa: E402
                               unmask)
from faceengine.scene.types import (Landmark, Placement, SceneObject, StaticVocab, VocabSource,  # noqa: E402
                                    place_scene_key, scene_vocab_list, slugify, vocab_entry, vocab_hash)
from fakes import (Collect, FakeCam, FakeEngine, ManualClock, mk_res, mk_view, pose, textured)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# every §12 + §19.5 key with its expected type
SPEC_KEYS = {
    # events
    "events_enable": bool, "events_hz": float, "events_dir": str, "events_jsonl": bool, "events_max_mb": int,
    "events_keep_days": int, "events_stdout": bool, "events_db": str, "events_queue": int, "events_ring": int,
    "analysers": str, "plugin_dir": str, "plugin_opts": str, "plugin_max_errors": int, "plugin_budget_ms": float,
    # presence
    "presence_enter_n": int, "presence_enter_s": float, "presence_leave_s": float, "identity_settle_s": float,
    "presence_stall_flush_s": float,
    # source health / secrets
    "cam_open_timeout_ms": int, "cam_read_timeout_ms": int, "cam_reconnect_after_s": float,
    "cam_reconnect_max_s": float, "secrets_env": str, "health_result_age_s": float, "health_fps_low": float,
    # service / web
    "http_enable": bool, "http_host": str, "http_port": int, "http_token": str, "http_max_streams": int,
    "web_fps": float, "web_width": int, "web_jpeg_q": int, "watchdog_s": float, "cam_stall_fatal_s": float,
    "service_retry_max_s": float, "shutdown_grace_s": float, "heartbeat_path": str, "supervise_boot_s": float,
    "supervise_hang_s": float, "supervise_backoff_max_s": float, "supervise_healthy_s": float,
    # scene
    "scene_enable": bool, "scene_model": str, "scene_vocab": str, "scene_conf": float, "scene_hz": float,
    "scene_idle_hz": float, "scene_min_hz": float, "scene_imgsz": int, "dev_scene": str, "scene_build_live": bool,
    "scene_budget_ms": float, "scene_hold_s": float, "scene_event_classes": str,
    # vocabulary (§19.5)
    "vocab_path": str, "scene_vocab_on": str, "vocab_max": int, "vocab_rebuild_debounce_s": float,
    "vocab_embed_device": str, "vp_min_box_px": int, "show_objects": bool, "object_near_person": float,
    # places
    "places_dir": str, "landmark_classes": str, "align_check_s": float, "align_full_s": float, "align_diff": float,
    "align_width": int, "align_features": int, "align_min_inliers": int, "align_shift": float, "align_confirm": int,
    "align_fail_n": int, "align_auto_redetect": bool, "zone_enter_s": float, "zone_leave_s": float,
    "zone_margin": float, "zone_dwell_s": float, "dwell_repeat_s": float, "door_margin": float,
    "door_confirm_n": int, "door_cooldown_s": float, "door_edge_s": float, "show_zones": bool,
    # behaviours
    "behaviours": str, "phone_min_s": float, "phone_gap_s": float, "phone_pitch": float, "phone_pitch_sign": int,
    "phone_hand_r": float, "posture_hold_s": float, "lying_angle": float, "lying_min_s": float,
    "lying_gap_s": float, "sitting_knee_deg": float, "asleep_min_s": float, "asleep_gap_s": float,
    "asleep_motion": float, "holding_classes": str, "holding_min_s": float, "holding_gap_s": float,
    # rules / notifications / stats
    "rules_enable": bool, "rules_path": str, "notify_dry_run": bool, "notify_queue": int,
    "notify_max_per_min": int, "summary_time": str, "stats_dangling_cap_s": float,
}


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


# ============================================================================================== config
def test_config_has_every_spec_key_and_set_coerces():
    cfg = Config()
    for k, t in SPEC_KEYS.items():
        assert hasattr(cfg, k), f"missing config key {k}"
        v = getattr(cfg, k)
        assert type(v) is t, f"{k}: {type(v).__name__} != {t.__name__}"
        cfg.set(k, str(v))                                   # CLI-style string round-trip keeps type and value
        assert type(getattr(cfg, k)) is t and getattr(cfg, k) == v, k
    cfg.set("scene_hz", "2")
    assert cfg.scene_hz == 2.0 and isinstance(cfg.scene_hz, float)
    cfg.set("show_objects", "off")
    assert cfg.show_objects is False
    cfg.set("vocab_max", "32")
    assert cfg.vocab_max == 32
    try:
        cfg.set("nosuchkey", "1")
        raise AssertionError("unknown key must raise")
    except KeyError:
        pass


def test_config_defaults_match_spec():
    cfg = Config()
    assert cfg.events_hz == 10.0 and cfg.presence_leave_s == 3.0 and cfg.http_host == "127.0.0.1"
    assert cfg.scene_model == "yoloe-26s-seg" and cfg.dev_scene == "trt:0,ov:GPU.0,ov:CPU"
    assert cfg.vocab_path.replace("\\", "/").endswith("data/vocab/vocab.json")
    assert cfg.vocab_embed_device == "cpu" and cfg.vp_min_box_px == 16 and cfg.object_near_person == 0.6
    cat = cfg.list("scene_vocab")
    assert len(cat) == 30 and cat[0] == "door" and cat[-1] == "guitar" and "game controller" in cat
    on = cfg.list("scene_vocab_on")
    assert set(on) <= set(cat) and len(on) == 10
    assert set(cfg.list("landmark_classes")) <= set(cat) and set(cfg.list("holding_classes")) <= set(cat)


def test_config_list():
    cfg = Config()
    cfg.set("scene_event_classes", " door, ,cell phone,,  cup ")
    assert cfg.list("scene_event_classes") == ["door", "cell phone", "cup"]
    cfg.set("scene_event_classes", "")
    assert cfg.list("scene_event_classes") == []
    try:
        cfg.list("nosuchkey")
        raise AssertionError("unknown key must raise")
    except KeyError:
        pass


def test_existing_config_behaviour_unchanged():
    cfg = Config()
    cfg.set("t_accept", "0.4")
    cfg.set("use_reid", "no")
    cfg.set("max_templates", "12")
    assert cfg.t_accept == 0.4 and cfg.use_reid is False and cfg.max_templates == 12


# ============================================================================================== plugins
def test_registry_register_select_get():
    reg: Registry = Registry("thing")

    @reg.register("a")
    class A:
        name = ""

    @reg.register("b")
    class B:
        pass

    @reg.register("c")
    class C:
        pass

    assert A.name == "a" and B.name == "b" and reg.names() == ["a", "b", "c"]
    assert reg.get("b") is B and "c" in reg and len(reg) == 3
    assert reg.select("all") == [A, B, C]
    assert reg.select("all,-b") == [A, C]
    assert reg.select("all, -a , -c") == [B]
    assert reg.select("c,a") == [C, A]
    assert reg.select("a,b,-b") == [A]
    assert reg.select("") == [] and reg.select("none") == []
    try:
        reg.get("zzz")
        raise AssertionError("get(unknown) must raise")
    except KeyError as e:
        assert "a, b, c" in str(e)
    # duplicate name -> ValueError; the same object again is a no-op
    try:
        reg.register("a")(type("A2", (), {}))
        raise AssertionError("duplicate must raise")
    except ValueError:
        pass
    reg.register("a")(A)
    assert reg.get("a") is A


def test_registry_unknown_warns_once():
    reg: Registry = Registry("thing")
    reg.register("x")(type("X", (), {}))
    h = _Records()
    lg = logging.getLogger("faceengine.plugins")
    lg.addHandler(h)
    try:
        assert reg.select("x,nope") == [reg.get("x")]
        assert reg.select("all,-nope,nope") == [reg.get("x")]
    finally:
        lg.removeHandler(h)
    warns = [r for r in h.records if r.levelno == logging.WARNING and "nope" in r.getMessage()]
    assert len(warns) == 1, [r.getMessage() for r in h.records]


def test_registry_accepts_frozen_instances():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Metric:
        name: str
        kind: str

    reg: Registry = Registry("metric")
    m = reg.register("phone_minutes")(Metric("phone_minutes", "sum_duration"))
    assert reg.get("phone_minutes") is m
    assert plugins.METRICS.kind == "metric" and plugins.BEHAVIOURS.kind == "behaviour"
    assert {r.kind for r in (plugins.SINKS, plugins.NOTIFIERS, plugins.ANALYSERS)} == {"sink", "notifier", "analyser"}


def test_parse_opts():
    o = parse_opts("fridge_raid.min_s=30; fridge_raid.after_hour=23;x.flag=on;bad;=1;y.=2")
    assert o == {"fridge_raid": {"min_s": "30", "after_hour": "23"}, "x": {"flag": "on"}}
    assert parse_opts("") == {}


def test_resolve_params():
    cfg = Config()

    class Builtin:
        name = "phone_use"
        params = {"min_s": "phone_min_s", "gap_s": "phone_gap_s", "sign": "phone_pitch_sign"}

    p = resolve_params(Builtin, cfg)
    assert p.min_s == 5.0 and p.gap_s == 3.0 and p.sign == 1

    class Broken:
        name = "broken"
        params = {"x": "no_such_field"}

    try:
        resolve_params(Broken, cfg)
        raise AssertionError("missing config field must raise AttributeError")
    except AttributeError as e:
        assert "no_such_field" in str(e)

    class DropIn:
        name = "fridge_raid"
        defaults = dict(min_s=20.0, gap_s=5.0, after_hour=23, loud=False, label="x")

    p = resolve_params(DropIn, cfg)
    assert (p.min_s, p.after_hour, p.loud, p.label) == (20.0, 23, False, "x")
    cfg.set("plugin_opts", "fridge_raid.min_s=30;fridge_raid.after_hour=1;fridge_raid.loud=yes;"
                           "fridge_raid.label=hi;fridge_raid.gap_s=abc;fridge_raid.nope=1;other.min_s=99")
    h = _Records()
    lg = logging.getLogger("faceengine.plugins")
    lg.addHandler(h)
    lg.propagate = False
    try:
        p = resolve_params(DropIn, cfg)
    finally:
        lg.removeHandler(h)
        lg.propagate = True
    msgs = " | ".join(r.getMessage() for r in h.records)
    assert "gap_s" in msgs and "nope" in msgs, msgs
    assert p.min_s == 30.0 and isinstance(p.min_s, float)
    assert p.after_hour == 1 and isinstance(p.after_hour, int)
    assert p.loud is True and p.label == "hi"
    assert p.gap_s == 5.0, "a bad value keeps the default"
    assert not hasattr(p, "nope")


def test_error_budget_disables_and_recovers():
    calls = []
    fired = []

    def boom():
        calls.append(1)
        raise RuntimeError("bad item")

    lg = logging.getLogger("faceengine.plugins")
    old, lg.disabled = lg.disabled, True                     # keep the expected tracebacks out of the output
    try:
        b = ErrorBudget("p", 3, on_disable=lambda name, exc: fired.append((name, type(exc).__name__)),
                        clock=ManualClock())
        assert b.call(boom) is None and b.call(boom) is None and b.errors == 2
        assert b.call(lambda: 42) == 42 and b.errors == 0, "a success resets the consecutive count"
        for _ in range(3):
            b.call(boom)
        assert b.disabled and b.errors == 3 and b.total == 5
        n = len(calls)
        assert b.call(boom) is None and len(calls) == n, "disabled: not called any more"
        assert fired == [("p", "RuntimeError")]
        b.reset()
        assert not b.disabled and b.call(lambda x: x * 2, 4) == 8
        # on_disable with no arguments / one argument
        got = []
        ErrorBudget("q", 1, on_disable=lambda: got.append("0")).call(boom)
        ErrorBudget("r", 1, on_disable=lambda n: got.append(n)).call(boom)
        assert got == ["0", "r"]
    finally:
        lg.disabled = old


def test_load_user_plugins():
    with tempfile.TemporaryDirectory() as d:
        Path(d, "good_one.py").write_text(
            "from faceengine.plugins import BEHAVIOURS\n"
            "@BEHAVIOURS.register('wp0_test_good')\n"
            "class Good:\n"
            "    defaults = dict(min_s=1.0)\n", encoding="utf-8")
        Path(d, "broken.py").write_text("def oops(:\n", encoding="utf-8")
        Path(d, "_private.py").write_text("raise SystemExit('must not be imported')\n", encoding="utf-8")
        Path(d, "README.md").write_text("not python", encoding="utf-8")
        lg = logging.getLogger("faceengine.plugins")
        old, lg.disabled = lg.disabled, True
        try:
            errs = load_user_plugins(d)
            assert len(errs) == 1 and errs[0].startswith("broken.py"), errs
            assert "wp0_test_good" in plugins.BEHAVIOURS
            assert plugins.BEHAVIOURS.get("wp0_test_good").name == "wp0_test_good"
            errs2 = load_user_plugins(d)                     # idempotent: no duplicate-name error
            assert len(errs2) == 1 and errs2[0].startswith("broken.py"), errs2
            assert load_user_plugins(Path(d) / "missing") == []
        finally:
            lg.disabled = old
            plugins.BEHAVIOURS.unregister("wp0_test_good")
            sys.modules.pop("fe_user.good_one", None)


def test_load_user_plugins_exit_and_half_failing():
    with tempfile.TemporaryDirectory() as d:
        Path(d, "a_exit.py").write_text("raise SystemExit('needs config')\n", encoding="utf-8")
        Path(d, "b_ok.py").write_text(
            "from faceengine.plugins import BEHAVIOURS\n"
            "@BEHAVIOURS.register('wp0_test_b_ok')\n"
            "class B:\n"
            "    pass\n", encoding="utf-8")
        Path(d, "c_half.py").write_text(
            "from faceengine.plugins import BEHAVIOURS, SINKS\n"
            "@BEHAVIOURS.register('wp0_test_half_b')\n"
            "class H:\n"
            "    pass\n"
            "@SINKS.register('wp0_test_half_s')\n"
            "class S:\n"
            "    pass\n"
            "import no_such_module_wp0_xyz\n", encoding="utf-8")
        lg = logging.getLogger("faceengine.plugins")
        old, lg.disabled = lg.disabled, True
        try:
            errs = load_user_plugins(d)                      # SystemExit does not escape
            assert len(errs) == 2, errs
            assert errs[0] == "a_exit.py: SystemExit: needs config", errs
            assert errs[1].startswith("c_half.py: ModuleNotFoundError"), errs
            assert "wp0_test_b_ok" in plugins.BEHAVIOURS, "files after a SystemExit still load"
            assert "wp0_test_half_b" not in plugins.BEHAVIOURS and "wp0_test_half_s" not in plugins.SINKS
            assert all(getattr(c, "name", "") != "wp0_test_half_b" for c in plugins.BEHAVIOURS.select("all"))
            assert "fe_user.c_half" not in sys.modules and "fe_user.a_exit" not in sys.modules
            errs2 = load_user_plugins(d)                     # retried cleanly: same errors, no duplicate-name one
            assert [e.split(":")[0] for e in errs2] == ["a_exit.py", "c_half.py"], errs2
            assert not any("duplicate" in e for e in errs2), errs2
        finally:
            lg.disabled = old
            for n in ("wp0_test_b_ok", "wp0_test_half_b"):
                plugins.BEHAVIOURS.unregister(n)
            plugins.SINKS.unregister("wp0_test_half_s")
            for m in ("fe_user.a_exit", "fe_user.b_ok", "fe_user.c_half"):
                sys.modules.pop(m, None)


# ============================================================================================== redact
def test_mask_url_cases():
    assert mask_url("rtsp://u:p@ss@h:554/x") == "rtsp://***@h:554/x"
    assert mask_url("rtsp://admin@cam.local/stream1") == "rtsp://***@cam.local/stream1"
    assert mask_url("rtsp://h/x?pwd=secret&ch=1") == "rtsp://h/x?pwd=***&ch=1"
    assert mask_url("http://h/live?user=bob&token=abc123") == "http://h/live?user=***&token=***"
    assert mask_url("rtsp://u:p@h/x?Password=zz") == "rtsp://***@h/x?Password=***"
    for plain in ("0", "C:\\videos\\clip one.mp4", "rtsp://192.168.1.20:554/stream1", "http://h/x?channel=2"):
        assert mask_url(plain) == plain, plain
    assert mask_url(None) == "" and mask_url(3) == "3"
    for s in ("rtsp://u:p@ss@h:554/x?pwd=1", "http://a:b@h/x?token=t&sig=s"):
        once = mask_url(s)
        assert mask_url(once) == once, "idempotent"
    tpl = "rtsp://${CAM_USER}:${CAM_PASS}@192.168.1.20/stream1?token=${CAM_TOKEN}"
    assert mask_url(tpl) == tpl, "placeholders are not secrets"
    assert mask_url("rtsp://admin:${CAM_PASS}@h/x") == "rtsp://***@h/x", "a literal user next to a placeholder"
    # unencoded '/' or whitespace in a password: masked whole
    assert mask_url("rtsp://admin:pa/ss@192.168.1.20/x") == "rtsp://***@192.168.1.20/x"
    assert mask_url("rtsp://admin:pa ss@192.168.1.20/x") == "rtsp://***@192.168.1.20/x"
    assert mask_url("rtsp://admin:p/a@ss@h:554/x?ch=1") == "rtsp://***@h:554/x?ch=1"
    for s in ("rtsp://admin:pa/ss@h/x", "rtsp://admin:pa ss@h/x"):
        assert mask_url(mask_url(s)) == mask_url(s), "idempotent"
    # secret query params by name stem
    assert (mask_url("rtsp://h/cam/realmonitor?channel=1&subtype=0&authbasic=YWRtaW46cGFzcw==")
            == "rtsp://h/cam/realmonitor?channel=1&subtype=0&authbasic=***")
    assert mask_url("rtsp://h/x?passphrase=s&credential=c") == "rtsp://h/x?passphrase=***&credential=***"
    assert mask_url("http://h/x?access_key=a&api_key=b&client_secret=c") == \
        "http://h/x?access_key=***&api_key=***&client_secret=***"
    assert mask_url("rtsp://h/x?keyframe=1&subtype=0&channel=2") == "rtsp://h/x?keyframe=1&subtype=0&channel=2"
    # short camera parameter names, matched whole (not as stems)
    from faceengine.redact import has_credentials, is_secret_param
    assert mask_url("rtsp://h/x?pw=abc") == "rtsp://h/x?pw=***"
    assert mask_url("rtsp://h/x?u=admin&p=secret&ch=1") == "rtsp://h/x?u=***&p=***&ch=1"
    assert mask_url("rtsp://h/x?usr=a&uid=b&login=c&pin=1234&sessionid=s&ticket=t") == \
        "rtsp://h/x?usr=***&uid=***&login=***&pin=***&sessionid=***&ticket=***"
    assert has_credentials("rtsp://h/x?pw=abc") and has_credentials("rtsp://h/x?usr=a&p=b")
    for plain in ("rtsp://h/x?group=1&step=2&loop=0&profile=main&stream=0", "rtsp://h/x?id=4"):
        assert mask_url(plain) == plain and not has_credentials(plain), plain
    assert is_secret_param("pw") and is_secret_param("P") and not is_secret_param("group")


def test_mask_bare_assignments_and_argv():
    from faceengine.redact import mask_argv
    assert mask_text("python run.py --set http_token=Sup3rSecret --set http_host=0.0.0.0") == \
        "python run.py --set http_token=*** --set http_host=0.0.0.0"
    assert mask_text("login failed: password=hunter2, retry") == "login failed: password=***, retry"
    assert mask_text("X-Api-Key: abc123def") == "X-Api-Key: ***"
    for plain in ("tokens=5 queued", "keyframe=1", "token=${HTTP_TOKEN}"):
        assert mask_text(plain) == plain, (plain, mask_text(plain))
    argv = ["python", "run.py", "--serve", "--set", "http_token=Sup3rSecret", "--set=ntfy_key=abc",
            "--set", "http_host=0.0.0.0", "--set", "source=rtsp://u:p@h/x?pw=1", "--source", "rtsp://u:p@h/x"]
    out = mask_argv(argv)
    assert out == ["python", "run.py", "--serve", "--set", "http_token=***", "--set=ntfy_key=***",
                   "--set", "http_host=0.0.0.0", "--set", "source=rtsp://***@h/x?pw=***", "--source",
                   "rtsp://***@h/x"], out
    assert "Sup3rSecret" not in " ".join(out) and "abc" not in " ".join(out)


def test_mask_text_in_free_text():
    msg = "could not open source rtsp://u:p@h/x (timeout); retry http://k:v@other:80/a?auth=zz next"
    out = mask_text(msg)
    assert "u:p" not in out and "k:v" not in out and "zz" not in out
    assert "rtsp://***@h/x" in out and "http://***@other:80/a?auth=***" in out
    assert mask_text("bob@example.com wrote") == "bob@example.com wrote"
    # a port is not a password: the whitespace fallback does not swallow the rest of the line
    line = "could not open rtsp://h:554/x (timeout); mail bob@example.com"
    assert mask_text(line) == line
    assert mask_text("could not open rtsp://admin:pa ss@h/x now") == "could not open rtsp://***@h/x now"
    assert mask_text("open rtsp://admin:pa/ss@h/x failed") == "open rtsp://***@h/x failed"


def test_mask_text_notifier_secrets():
    tg = "HTTPError for https://api.telegram.org/bot123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw/sendMessage"
    out = mask_text(tg)
    assert "AAHdq" not in out and out.endswith("/bot***/sendMessage"), out
    dc = "POST https://discord.com/api/webhooks/1122334455/abcDEF-123_xyzXYZ987654 failed: 404"
    out = mask_text(dc)
    assert "abcDEF" not in out and "/webhooks/1122334455/*** failed: 404" in out, out
    hdr = "headers={'Authorization': 'Bearer sk-live-0123456789abcdef', 'X': 1}"
    out = mask_text(hdr)
    assert "0123456789" not in out and "'Authorization': 'Bearer ***'" in out, out
    assert mask_text("Authorization: Basic dXNlcjpwYXNz") == "Authorization: Basic ***"
    assert mask_text("authorization=Zm9vYmFyYmF6") == "authorization=***"
    assert mask_text("got Bearer eyJhbGciOiJIUzI1NiJ9.e30.x end") == "got Bearer *** end"
    for s in (tg, dc, hdr, "Authorization: Basic dXNlcjpwYXNz"):       # idempotent
        assert mask_text(mask_text(s)) == mask_text(s)
    for plain in ("Authorization: Bearer ${TOKEN}", "the bearer of bad news", "see /bottle/x and webhooks docs",
                  "Authorization failed"):
        assert mask_text(plain) == plain, (plain, mask_text(plain))


def test_error_budget_masks_errors():
    import logging as _logging
    recs = []

    class H(_logging.Handler):
        def emit(self, r):
            recs.append(r.getMessage())
    h = H()
    lg = _logging.getLogger("faceengine.plugins")
    lg.addHandler(h)
    try:
        def boom():
            raise RuntimeError("could not reach rtsp://admin:hunter2@cam/x?token=abc123")
        b = ErrorBudget("p", 2)
        b.call(boom)
        b.call(boom)
    finally:
        lg.removeHandler(h)
    assert "hunter2" not in b.last_error and "abc123" not in b.last_error, b.last_error
    assert recs and all("hunter2" not in m and "abc123" not in m for m in recs), recs


def test_backend_error_line_skips_location_lines():
    from faceengine.backends import _error_line
    e = RuntimeError("Exception from src\\inference\\src\\cpp\\core.cpp:120:\n"
                     "Check 'x' failed at src/plugin.cpp:42:\nGatherElements shape inference failed")
    assert _error_line(e).startswith("Check 'x' failed") or _error_line(e).startswith("GatherElements"), _error_line(e)
    assert not _error_line(e).startswith("Exception from")
    assert _error_line(RuntimeError("")) == "RuntimeError"
    assert _error_line(ValueError("plain one\nmore")) == "plain one"


def test_has_credentials():
    assert has_credentials("rtsp://u:p@h/x")
    assert has_credentials("rtsp://admin@h/x")
    assert has_credentials("rtsp://h/x?pwd=1")
    assert not has_credentials("rtsp://${CAM_USER}:${CAM_PASS}@h/x")
    assert not has_credentials("rtsp://h/x?token=${T}")
    assert not has_credentials("rtsp://***@h/x")
    assert not has_credentials("0") and not has_credentials("C:\\v.mp4") and not has_credentials(None)
    assert has_credentials("rtsp://admin:pa/ss@192.168.1.20/x")
    assert has_credentials("rtsp://admin:pa ss@192.168.1.20/x")
    assert has_credentials("rtsp://h/cam/realmonitor?channel=1&authbasic=YWRtaW46cGFzcw==")
    assert has_credentials("rtsp://h/x?passphrase=s") and has_credentials("rtsp://h/x?credential=c")
    assert not has_credentials("rtsp://h:554/cam/realmonitor?channel=1&subtype=0")
    assert not has_credentials("rtsp://h/x?authbasic=${CAM_AUTH}")


def test_unmask():
    real = "rtsp://u:p@h/x"
    assert unmask(mask_url(real), (None, "0", real)) == real
    assert unmask("rtsp://***@other/x", (real,)) is None
    assert unmask("0", ["0"]) == "0"


def test_expand_source():
    os.environ["WP0_TEST_USER"] = "envuser"
    os.environ.pop("WP0_TEST_PASS", None)
    try:
        with tempfile.TemporaryDirectory() as d:
            env = Path(d, "secrets.env")
            env.write_text("# comment\nWP0_TEST_PASS = 'p@ss:w'\nexport WP0_TEST_USER=fileuser\nBAD LINE\n",
                           encoding="utf-8")
            s = "rtsp://${WP0_TEST_USER}:${WP0_TEST_PASS}@h/x?k=${WP0_UNKNOWN}"
            out = expand_source(s, env)
            assert out == "rtsp://envuser:p@ss:w@h/x?k=${WP0_UNKNOWN}", out   # environ wins; unknown kept
            env.write_text("WP0_TEST_PASS=changed\n", encoding="utf-8")       # read on every call
            assert expand_source(s, env).startswith("rtsp://envuser:changed@h")
            assert expand_source("rtsp://h/x", env) == "rtsp://h/x" and expand_source(None) == ""
            assert expand_source(s, Path(d, "missing.env")).startswith("rtsp://envuser:${WP0_TEST_PASS}@")
    finally:
        os.environ.pop("WP0_TEST_USER", None)


def test_redacting_formatter_masks_args_and_traceback():
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(RedactingFormatter("%(asctime)s %(levelname).1s %(name)s: %(message)s", "%H:%M:%S"))
    lg = logging.getLogger("faceengine.wp0test")
    lg.addHandler(h)
    lg.propagate = False
    lg.setLevel(logging.DEBUG)
    try:
        lg.info("opening %s", "rtsp://u:p@h/x")
        try:
            raise RuntimeError("could not open source rtsp://u:p@h/x")
        except RuntimeError:
            lg.exception("startup failed for %s", "rtsp://u:p@h/x?pwd=zz")
    finally:
        lg.removeHandler(h)
    out = buf.getvalue()
    assert "Traceback" in out and "RuntimeError" in out
    assert "u:p" not in out and "zz" not in out, out
    assert "RuntimeError: could not open source rtsp://***@h/x" in out, out
    assert "opening rtsp://***@h/x" in out and "startup failed for rtsp://***@h/x?pwd=***" in out, out


# ============================================================================================== events
def test_event_roundtrip_and_omissions():
    ev = Event("behaviour_ended", wall=1795545600.12, ts=8123.4, seq=4412, run="20261124-093011-4412",
               scene="cam-integrated-webcam", subject="id:3", identity=np.int64(3), name="Alice", place="couch",
               place_name="Couch", place_kind="couch", what="phone_use", duration=np.float32(742.5),
               data={"peak": np.float64(0.93), "reason": "off", "object": "cell phone", "arr": np.arange(3),
                     "ok": np.bool_(True), "t": (1, 2), "bad": float("nan")})
    d = ev.to_dict()
    for k in ("unnamed", "conf", "direction", "level"):
        assert k not in d, k
    assert d["identity"] == 3 and type(d["identity"]) is int
    assert d["duration"] == 742.5 and type(d["duration"]) is float
    assert d["data"]["peak"] == 0.93 and d["data"]["arr"] == [0, 1, 2] and d["data"]["ok"] is True
    assert d["data"]["t"] == [1, 2] and d["data"]["bad"] is None
    js = ev.to_json()
    assert js.startswith('{"type":"behaviour_ended","wall":1795545600.12') and ": " not in js
    back = Event.from_dict(__import__("json").loads(js))
    assert back.to_dict() == d
    e2 = Event("person_entered_view", ts=0.0, level="notice", unnamed=True, name="Zoë")
    d2 = e2.to_dict()
    assert d2 == {"type": "person_entered_view", "wall": 0.0, "ts": 0.0, "seq": 0, "unnamed": True, "name": "Zoë",
                  "level": "notice"}, d2
    assert "Zoë" in e2.to_json()
    assert Event.from_dict({"type": "x", "future_field": 1}).type == "x"
    assert Event.from_dict(d2).level == "notice" and Event.from_dict({"type": "x"}).level == "info"


def test_pkey_of():
    assert pkey_of(mk_view(5, ident=3)) == "id:3"                       # named
    assert pkey_of(mk_view(6, ident=12, unnamed=True)) == "id:12"      # unnamed gallery person
    assert pkey_of(mk_view(7, anon=7)) == "anon:7"                     # anonymous
    hidden = mk_view(8, anon=4, label="Unknown #4")                    # a hidden identity is shown as anon
    assert hidden.identity is None and pkey_of(hidden) == "anon:4"
    assert pkey_of(mk_view(-3, kind="face", anon=9)) == "anon:9"


def test_builtin_event_types():
    need = {"person_entered_view", "person_left_view", "identity_changed", "unknown_appeared", "person_promoted",
            "identity_merged", "identity_removed", "identity_note", "zone_entered", "zone_left", "zone_dwell",
            "door_crossed", "line_crossed", "landmark_proposed", "landmarks_realigned", "landmark_lost",
            "view_lost", "behaviour_started", "behaviour_ended", "state_changed", "object_appeared", "object_gone",
            "scene_detector_state", "scene_vocab_changed", "scene_vocab_failed", "source_changed",
            "source_stalled", "source_reconnected", "source_recovered", "pipeline_stalled", "pipeline_recovered",
            "plugin_disabled", "service_started", "service_stopping", "rule_fired", "rule_suppressed",
            "notification_failed", "daily_summary"}
    assert need <= set(EVENT_TYPES), need - set(EVENT_TYPES)
    for n in BUILTIN_EVENT_TYPES:
        et = EVENT_TYPES[n]
        assert et.category in CATEGORIES, n
        if et.ends is not None:
            assert et.ends in EVENT_TYPES, f"{n}.ends={et.ends} is not registered"
        assert render_title(Event(n)), n                               # an empty event never breaks a title
    assert EVENT_TYPES["behaviour_started"].ends == "behaviour_ended"
    assert EVENT_TYPES["zone_entered"].ends == "zone_left"
    assert EVENT_TYPES["person_entered_view"].ends == "person_left_view"
    assert all(EVENT_TYPES[n].internal for n in ("rule_fired", "rule_suppressed", "notification_failed"))
    assert not EVENT_TYPES["daily_summary"].internal
    # idempotent registration
    a = event_type("wp0_custom", "behaviour", "{who} did it")
    assert event_type("wp0_custom", "behaviour", "{who} did it") is a
    EVENT_TYPES.pop("wp0_custom")


def test_render_title():
    ev = Event("behaviour_ended", name="Alice", what="phone_use", duration=742.5)
    assert render_title(ev) == "Alice stopped phone_use after 742 s", render_title(ev)   # round-half-even
    assert render_title(Event("person_left_view")) == "Someone left the view after ? s"
    ev = Event("state_changed", name="Bob", what="posture", data={"from": "sitting", "to": "lying"})
    assert render_title(ev) == "Bob: posture sitting -> lying"
    assert render_title(Event("source_changed", data={"name": "clip.mp4"})) == "Source: clip.mp4"
    assert render_title(Event("x"), "{data.__class__} {x[0]} {nope}") == "? ? ?"
    assert render_title(Event("unregistered_type")) == "unregistered_type"


# ============================================================================================== contexts
def test_frame_ctx_and_analyser():
    v = mk_view(1, ident=3)
    p = PersonCtx("id:3", 1, v, "person", 3, "Alice", False, False, True, np.array([0.1, 0.2, 0.3, 0.9]),
                  v.pose, None, (0.2, 0.9), (0.2, 0.6), (0.2, 0.55), 0.1)
    assert p.point("feet") == (0.2, 0.9) and p.point("hips") == (0.2, 0.6) and p.point("center") == (0.2, 0.55)
    p.zones.add("couch")
    q = PersonCtx("anon:2", 2, v, "person", None, "Unknown #2", False, False, True, np.zeros(4), None, None, None,
                  None, (0.5, 0.5), None)
    assert q.zones == set() and q.tags == {}, "per-instance default containers"
    c = Collect()
    ctx = FrameCtx(mk_res(1.0, [v]), 1.0, time.time(), 1920, 1080, True, "cam-x", 21, people=[p, q],
                   active={"id:3": {"phone_use"}}, emit=c)
    assert ctx.person("anon:2") is q and ctx.person("id:9") is None
    assert ctx.is_active("id:3", "phone_use") and not ctx.is_active("anon:2", "phone_use")
    ctx.emit("zone_entered", subject="id:3", place="couch")
    assert c.types() == ["zone_entered"] and c.last().place == "couch"
    FrameCtx(None, 0.0, 0.0, 1, 1, False, "", 0).emit("anything", x=1)          # default emit is a no-op
    a = Analyser(Config(), None)
    assert a.order == 50 and a.services is None
    a.process(ctx)
    a.on_cut("source", None)
    a.tick(0.0, True)
    a.close("shutdown", ctx)


# ============================================================================================== scene types
def test_scene_object_is_read_only():
    o = SceneObject("cup", np.float32(0.8), [0.1, 0.2, 0.3, 0.4], poly=[[0, 0], [1, 0], [1, 1]])
    assert o.box.dtype == np.float32 and o.box.shape == (4,) and not o.box.flags.writeable
    assert o.poly.shape == (3, 2) and not o.poly.flags.writeable and isinstance(o.conf, float)
    assert abs(o.center[0] - 0.2) < 1e-6
    try:
        o.box[0] = 1.0
        raise AssertionError("box must be read-only")
    except ValueError:
        pass
    try:
        o.cls = "x"
        raise AssertionError("frozen")
    except AttributeError:
        pass


def test_vocab_helpers():
    cfg = Config()
    names = scene_vocab_list(cfg)
    assert names[:2] == ["door", "cell phone"] and len(names) == len(set(names))
    assert set(cfg.list("landmark_classes")) | set(cfg.list("holding_classes")) <= set(names)
    cfg.set("scene_vocab", "door,cup")
    cfg.set("landmark_classes", "door,fridge")
    cfg.set("holding_classes", "cup,mug")
    assert scene_vocab_list(cfg) == ["door", "cup", "fridge", "mug"]
    h = vocab_hash(["door", "cup"])
    assert len(h) == 8 and h == vocab_hash(["door", "cup"]) and h != vocab_hash(["cup", "door"])
    sv = StaticVocab(["door", "cup", "door"], conf={"cup": 0.4})
    assert isinstance(sv, VocabSource)
    assert sv.active() == (["door", "cup"], ["door", "cup"]) and sv.active_hash() == h
    assert sv.conf_for("cup") == 0.4 and sv.conf_for("door") is None and sv.version == 0
    assert vocab_entry(sv, "cup")["kind"] == "builtin" and vocab_entry(sv, "nope") is None
    assert vocab_entry(object(), "cup") is None
    assert StaticVocab.catalog(cfg).active()[0] == ["door", "cup", "fridge", "mug"]
    cfg.set("scene_vocab_on", "cup,tv")
    # §19.2 default ACTIVE set: scene_vocab_on + required (landmark, holding, cell phone)
    assert StaticVocab.from_cfg(cfg).active()[0] == ["cup", "tv", "door", "fridge", "mug", "cell phone"]
    cfg.set("scene_vocab_on", "tv,cup,laptop,remote")
    cfg.set("vocab_max", "6")                           # over the cap: optional ones dropped, required kept
    assert StaticVocab.from_cfg(cfg).active()[0] == ["tv", "cup", "door", "fridge", "mug", "cell phone"]
    cfg.set("vocab_max", "3")                           # required classes are never dropped
    assert StaticVocab.from_cfg(cfg).active()[0] == ["cup", "door", "fridge", "mug", "cell phone"]
    d = Config()
    act = StaticVocab.from_cfg(d).active()[0]
    want = list(dict.fromkeys(d.list("scene_vocab_on") + d.list("landmark_classes") + d.list("holding_classes")
                              + ["cell phone"]))
    assert act == want and len(act) < len(scene_vocab_list(d)), (act, want)
    assert StaticVocab.catalog(d).active()[0] == scene_vocab_list(d)


def test_landmark_and_placement():
    lm = Landmark("kitchen_door", "Kitchen door", "door", np.array([[0.6, 0.2], [0.7, 0.2], [0.7, 0.8]]),
                  line=np.array([[0.6, 0.8], [0.7, 0.8]]), inside="right", zone=False, crossing=True)
    d = lm.to_dict()
    assert d["poly"][1] == [0.7, 0.2] and d["line"][0] == [0.6, 0.8] and d["crossing"] is True
    back = Landmark.from_dict(__import__("json").loads(__import__("json").dumps(d)))
    assert back.id == "kitchen_door" and back.poly.shape == (3, 2) and back.inside == "right"
    line_only = Landmark.from_dict({"id": "hall", "name": "Hall", "kind": "line", "poly": None,
                                    "line": [[0.3, 0.9], [0.4, 0.6]]})
    assert line_only.poly is None and line_only.line.shape == (2, 2)
    pl = Placement(1, "cam-x", np.eye(3), False, "ok", {"kitchen_door": lm.poly}, {}, (lm,))
    assert pl.kind_of("kitchen_door") == "door" and pl.kind_of("nope") == "" and pl.get("kitchen_door") is lm


def test_place_scene_key():
    assert place_scene_key(FakeCam(name="Integrated Webcam", source="0")) == "cam-integrated-webcam"
    assert place_scene_key(FakeCam(name="", source="1")) == "cam-1"
    assert slugify("  Caméra  Pro (2) ") == "camera-pro-2"
    k1 = place_scene_key(FakeCam(source="rtsp://u:p@192.168.1.20:554/stream1?pwd=1", name="x"))
    k2 = place_scene_key(FakeCam(source="rtsp://${CAM_USER}:${CAM_PASS}@192.168.1.20:554/stream1", name="y"))
    k3 = place_scene_key(FakeCam(source="rtsp://192.168.1.20:554/stream2"))
    assert k1 == k2 and k1.startswith("net-") and len(k1) == 14 and k1 != k3
    assert "u:p" not in k1 and "192" not in k1
    # NVR channels selected by query get separate keys; param order and secret params do not matter
    c1 = place_scene_key(FakeCam(source="rtsp://nvr:554/cam/realmonitor?channel=1&subtype=0"))
    c2 = place_scene_key(FakeCam(source="rtsp://nvr:554/cam/realmonitor?channel=2&subtype=0"))
    c1b = place_scene_key(FakeCam(source="rtsp://a:b@nvr:554/cam/realmonitor?subtype=0&authbasic=Zm9v&channel=1"))
    c1c = place_scene_key(FakeCam(source="rtsp://nvr:554/cam/realmonitor?channel=1&subtype=0&token=${T}"))
    assert c1 != c2 and c1 == c1b == c1c, (c1, c2, c1b, c1c)
    # malformed URLs never raise, still strip userinfo
    for bad in ("rtsp://[fe80::1/x", "rtsp://h＃x/y", "rtsp://u:p@[bad/x?pwd=1"):
        k = place_scene_key(FakeCam(source=bad))
        assert k.startswith("net-") and len(k) == 14, (bad, k)
    assert (place_scene_key(FakeCam(source="rtsp://u:p@[bad/x?pwd=1"))
            == place_scene_key(FakeCam(source="rtsp://[bad/x")))
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "clip.mp4")
        kf = place_scene_key(FakeCam(is_file=True, source=f, name="clip.mp4"))
        assert kf.startswith("file-") and len(kf) == 15
        assert place_scene_key(FakeCam(is_file=True, source=f + "|sim=640x360")) == kf


# ============================================================================================== fakes
def test_fakes_engine_and_views():
    cam = FakeCam()
    eng = FakeEngine(cam, clock=ManualClock(5.0))
    assert eng.clock() == 5.0 and eng.next_result(None, timeout=0.01) is None
    r = eng.publish(mk_res(1.0, [mk_view(1, ident=3)]))
    assert r.src is cam and eng.next_result(None, 0.01) is r and eng.next_result(r, 0.01) is None
    legacy = FakeEngine(cam, next_result=False)
    assert getattr(legacy, "next_result", None) is None and not hasattr(legacy, "next_result")
    # a tap shadows the class methods; deleting the instance attribute restores them (like IdentityManager)
    ids = eng.ids
    seen = []
    orig = ids._event
    ids._event = lambda m: (orig(m), seen.append(m))
    eng.clusterer.on_event("x")                         # the clusterer kept the original bound method
    ids._event("hello")
    eng.clusterer.on_merge(7, 3)
    del ids._event
    ids._event("after")
    assert seen == ["hello"] and ids.notes == ["x", "hello", "after"] and ids.removed == [(7, 3)]
    # poses
    st, si, ly = pose("standing"), pose("sitting"), pose("lying")
    assert st.shape == (17, 3) and st[15, 1] > st[11, 1] > st[5, 1] > st[0, 1], "standing: head over feet"
    assert abs(si[13, 1] - si[11, 1]) < 0.1 * abs(si[11, 1] - si[5, 1]), "sitting: knees level with hips"
    w, h = np.ptp(ly[:, 0]), np.ptp(ly[:, 1])
    assert w > 1.3 * h, "lying: wider than tall"
    v = mk_view(2, anon=4, x=900, face=True, pitch=0.2)
    assert v.color_key == -4 and v.label == "Unknown #4" and v.face.pitch == 0.2
    assert v.box[0] < 900 < v.box[2] and v.face.box[1] >= v.box[1] - 1
    fv = mk_view(-1, kind="face", anon=2)
    assert fv.pose is None and fv.face is not None and fv.kind == "face"
    assert mk_view(3, ident=5, unnamed=True).label == "Person 5" and mk_view(3, ident=5).label == "Alice"
    img = textured(1, (320, 180))
    assert img.shape == (180, 320, 3) and img.dtype == np.uint8 and np.array_equal(img, textured(1, (320, 180)))
    assert img.std() > 20


# ============================================================================================== import weight
def test_contract_modules_are_light():
    code = ("import sys\n"
            "import faceengine.events.model, faceengine.events.context, faceengine.scene.types, faceengine.plugins\n"
            "import faceengine.redact, faceengine.config\n"
            "bad = [m for m in ('faceengine.engine', 'faceengine.ui', 'faceengine.identity', 'cv2', 'torch')\n"
            "       if m in sys.modules]\n"
            "assert not bad, bad\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and fn.__module__ == "__main__":
            fn()
            print("PASS", name)
