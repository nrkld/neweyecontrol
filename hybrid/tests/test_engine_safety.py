"""Engine ownership and fail-safe tests without hardware or inference libraries."""

import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from hybrid import engine, providers
from hybrid.tests.test_engine import (
    FakeClock,
    FakeCursor,
    FakeOverlay,
    FakeTargets,
    ScriptProvider,
    _gaze,
    _mouse,
    _ok_btn,
    _run,
)


@pytest.mark.parametrize(
    "failure",
    [
        "tracker",
        "wink",
        "filter",
        "profile",
        "mapper",
        "provider",
        "calibration",
        "interrupt",
        None,
    ],
)
def test_gaze_setup_cleanup(monkeypatch, failure):
    cam = SimpleNamespace(read=lambda: None, release=Mock())
    tr = SimpleNamespace(close=Mock())

    def step(name, result):
        def call(*args, **kwargs):
            if failure == name:
                raise ValueError(name)
            if name == "calibration" and failure == "interrupt":
                raise KeyboardInterrupt()
            return result

        return call

    modules = {
        "eyeconnect": {"config": SimpleNamespace()},
        "eyeconnect.gaze": {},
        "eyeconnect.ui": {},
        "eyeconnect.gaze.capture": {"Camera": lambda _: cam},
        "eyeconnect.main": {"make_tracker": step("tracker", tr)},
        "eyeconnect.gaze.wink": {"WinkTracker": step("wink", tr)},
        "eyeconnect.gaze.filter": {"GazeFilter": step("filter", object())},
        "eyeconnect.gaze.regressor": {"load_mapper": step("mapper", object())},
        "eyeconnect.ui.cursor": {
            "fullscreen_calibrate": step("calibration", (object(), 100, 100))
        },
    }
    for name, attrs in modules.items():
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(engine, "_ensure_repo_dir", lambda *a: None)
    monkeypatch.setattr(engine._wc, "screen_size", lambda: (100, 100))
    monkeypatch.setattr(engine, "pick_compute_device", lambda: ("cpu", "fake"))
    monkeypatch.setattr(
        engine._prof,
        "resolve_gaze_npz",
        lambda: None if failure == "profile" else "fake.npz",
    )
    monkeypatch.setattr(engine._prof, "resolve_gaze_meta", lambda: None)
    monkeypatch.setattr(providers, "GazeProvider", step("provider", object()))
    if failure:
        expected = (
            KeyboardInterrupt
            if failure == "interrupt"
            else (RuntimeError if failure == "profile" else ValueError)
        )
        with pytest.raises(expected):
            engine.build_gaze_provider(
                recalibrate=failure in ("calibration", "interrupt")
            )
    else:
        _, close = engine.build_gaze_provider()
        cam.release.assert_not_called()
        close()
        close()
    cam.release.assert_called_once()
    assert tr.close.call_count == (0 if failure == "tracker" else 1)


@pytest.mark.parametrize("stage", ["constructor", "start", "warmup", "auto", None])
def test_provider_ownership(monkeypatch, stage):
    release = Mock()
    instances = []

    class FakeAsync:
        def __init__(self, inner, on_stop):
            if stage == "constructor":
                raise ValueError(stage)
            self.on_stop = on_stop
            self.alive = False
            instances.append(self)

        def start(self, warmup_polls):
            assert warmup_polls == 3
            if stage == "start":
                raise ValueError(stage)
            self.alive = True
            if stage == "warmup":
                raise KeyboardInterrupt()

        def stop(self):
            return not self.alive

    monkeypatch.setattr(engine, "build_gaze_provider", lambda *a: (object(), release))
    monkeypatch.setattr(engine, "AsyncGaze", FakeAsync)
    if stage == "auto":

        def fail(*args):
            raise ValueError("auto")

        monkeypatch.setattr(engine, "AutoProvider", fail)
    if stage:
        with pytest.raises(KeyboardInterrupt if stage == "warmup" else ValueError):
            engine.build_provider()
    else:
        _, close = engine.build_provider("gaze")
        close()
        close()
    if stage in ("constructor", "start"):
        release.assert_called_once()
    else:
        release.assert_not_called()
        instances[0].alive = False
        instances[0].on_stop()
        instances[0].on_stop()
        if stage is None:
            close()
        release.assert_called_once()


def test_cleanup_runs_after_blocked_worker(monkeypatch):
    entered, unblock = threading.Event(), threading.Event()
    closed = []

    class FakeAsync:
        def __init__(self, inner, on_stop):
            def worker():
                try:
                    entered.set()
                    assert unblock.wait(5)
                finally:
                    on_stop()

            self.thread = threading.Thread(target=worker)

        def start(self, **kwargs):
            self.thread.start()
            assert entered.wait(5)

        def stop(self):
            self.thread.join(0.01)
            return not self.thread.is_alive()

    monkeypatch.setattr(engine, "AsyncGaze", FakeAsync)
    monkeypatch.setattr(
        engine,
        "build_gaze_provider",
        lambda *a: (object(), lambda: closed.append(threading.get_ident())),
    )
    ag, close = engine.build_provider("gaze")
    try:
        close()
        assert ag.thread.is_alive()
        assert closed == []
    finally:
        unblock.set()
        ag.thread.join(5)
    close()
    assert closed == [ag.thread.ident]


@pytest.mark.parametrize("source", ["gaze", "mouse"])
@pytest.mark.parametrize(
    "failure", ["move_false", "move_raise", "click_false", "click_raise", "poll"]
)
def test_loop_failure_terminates_and_resets(
    monkeypatch, tmp_path, caplog, source, failure
):
    cur, ov = FakeCursor((90, 110)), FakeOverlay()
    sample = _gaze(90, 110, "left") if source == "gaze" else _mouse(90, 110)
    sample = providers.PointerSample(
        sample.x, sample.y, True, "left", sample.note, source
    )
    prov = ScriptProvider([sample])
    prov.poll = Mock(wraps=prov.poll)
    if failure == "poll":
        prov.poll.side_effect = ValueError("poll failed")
    else:
        method = "set_pos" if failure.startswith("move") else "do_click"
        setattr(
            cur,
            method,
            Mock(
                return_value=False,
                side_effect=ValueError("cursor failed")
                if failure.endswith("raise")
                else None,
            ),
        )
    snaps, routers = [], []
    real_snap, real_router = engine.MagnetSnap, engine.ClickRouter

    def snap(*args):
        s = real_snap(*args)
        s.reset = Mock(wraps=s.reset)
        snaps.append(s)
        return s

    def router(*args, **kwargs):
        r = real_router(*args, **kwargs)
        r.reset = Mock(wraps=r.reset)
        routers.append(r)
        return r

    monkeypatch.setattr(engine, "MagnetSnap", snap)
    monkeypatch.setattr(engine, "ClickRouter", router)
    monkeypatch.setattr(engine._prof, "ensure_hybrid_dir", lambda: None)
    monkeypatch.setattr(engine._prof, "crash_log_path", lambda: tmp_path / "crash.log")
    ov.stop = Mock()
    with pytest.raises((RuntimeError, ValueError)):
        _run(
            prov,
            FakeTargets([_ok_btn()]),
            cur,
            ov,
            FakeClock(),
            source=source,
            max_iters=100,
        )
    assert 1 <= prov.poll.call_count <= 3
    assert all(s.reset.called and s.current is None for s in snaps)
    routers[0].reset.assert_called_once()
    assert ov.targets[-1] is None and ov.states[-1] is False
    ov.stop.assert_called_once()
    assert "terminating safely" in caplog.text
    if failure.startswith("move"):
        assert prov.notes == [] and cur.clicks == []


def test_none_move_result_is_accepted():
    cur, ov = FakeCursor((0, 0)), FakeOverlay()
    cur.set_pos = Mock(return_value=None)
    _run(
        ScriptProvider([_gaze(90, 110, "left")]),
        FakeTargets([_ok_btn()]),
        cur,
        ov,
        FakeClock(),
    )
    assert len(cur.clicks) == 1


def test_cli_closes_provider_when_loop_fails(monkeypatch):
    from hybrid.__main__ import main

    close = Mock()
    monkeypatch.setattr(engine, "build_provider", lambda *a, **k: (object(), close))
    monkeypatch.setattr(engine, "run_loop", Mock(side_effect=RuntimeError("failed")))
    with pytest.raises(RuntimeError, match="failed"):
        main(["--source", "mouse"])
    close.assert_called_once()
