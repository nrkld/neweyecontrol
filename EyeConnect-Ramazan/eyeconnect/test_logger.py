"""Фаза 3: SessionLog — лимиты, guard после close, потокобезопасность."""
import threading

import pytest

from eyeconnect.eval import logger as L
from eyeconnect.eval.logger import SessionLog


@pytest.fixture
def profdir(tmp_path, monkeypatch):
    monkeypatch.setattr(L.C, "PROFILE_DIR", tmp_path)
    return tmp_path


def test_write_after_close_no_raise(profdir):
    with pytest.warns(UserWarning):
        log = SessionLog(name="t", max_rows=100)
    log.close()
    assert log.gaze(1, 2) is False
    assert log.event("k") is False
    assert log.close() == log.path  # idempotent


def test_max_rows_cap(profdir):
    with pytest.warns(UserWarning):
        log = SessionLog(name="t", max_rows=5, flush_every=1)
    try:
        oks = [log.gaze(i, i) for i in range(7)]
        assert oks[:5] == [True] * 5
        assert oks[5] is False and oks[6] is False
        rows = log.path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) == 1 + 5  # header + 5
    finally:
        log.close()


def test_threads_no_crash(profdir):
    with pytest.warns(UserWarning):
        log = SessionLog(name="t", max_rows=1000, flush_every=7)
    try:
        def work(n):
            for i in range(50):
                log.gaze(i, i)
                if i % 10 == 0:
                    log.event(f"k{n}")

        ths = [threading.Thread(target=work, args=(n,)) for n in range(4)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        assert log._n == 4 * (50 + 5)
        rows = log.path.read_text(encoding="utf-8").strip().splitlines()
        assert len(rows) == 1 + log._n
    finally:
        log.close()
