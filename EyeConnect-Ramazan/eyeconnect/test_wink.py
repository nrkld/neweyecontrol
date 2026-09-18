"""WinkTracker: eye_w пробрасывается наружу для детектора сдвига головы."""

import numpy as np

from eyeconnect.gaze.wink import WinkTracker


class FakeInner:
    def __init__(self, dbg):
        self._dbg = dbg

    def process(self, bgr):
        return np.array([0.1, 0.2]), 0.9, dict(self._dbg)

    def close(self):
        pass


class FakeEar:
    def __init__(self, dbg):
        self._dbg = dbg

    def process(self, bgr):
        return None, 0.0, dict(self._dbg)

    def close(self):
        pass


FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def test_eye_w_from_inner_preserved():
    wt = WinkTracker(inner=FakeInner({"eye_w": 33.0}))
    wt.ear_tracker = FakeEar({})
    try:
        _, _, dbg = wt.process(FRAME)
        assert dbg.get("eye_w") == 33.0, dbg
    finally:
        wt.close()


def test_eye_w_from_ear_tracker():
    # unigaze/l2cs сами eye_w не дают — берём из ear-трекера (facemesh)
    wt = WinkTracker(inner=FakeInner({}))
    wt.ear_tracker = FakeEar({"ear_l": 0.25, "ear_r": 0.26, "eye_w": 31.0})
    try:
        _, _, dbg = wt.process(FRAME)
        assert dbg.get("eye_w") == 31.0, dbg
    finally:
        wt.close()


def test_no_eye_w_no_key():
    wt = WinkTracker(inner=FakeInner({}))
    wt.ear_tracker = FakeEar({})
    try:
        _, _, dbg = wt.process(FRAME)
        assert "eye_w" not in dbg, dbg
    finally:
        wt.close()
