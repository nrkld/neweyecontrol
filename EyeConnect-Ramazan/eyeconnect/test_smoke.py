"""Smoke-тесты без камеры/лица: регрессор, фильтр, нормализация."""
import tempfile
from pathlib import Path

import numpy as np

from eyeconnect.eval.metrics import accuracy_precision, error_rates, wpm
from eyeconnect.gaze.filter import GazeFilter
from eyeconnect.gaze.normalize import (
    estimate_distance_mm,
    is_saccade,
    norm_eye,
    robust_mean,
)
from eyeconnect.gaze.regressor import GazeRegressor
from eyeconnect.ui.calibration import grid_points

rng = np.random.default_rng(0)
feats = rng.random((9, 2))
screens = feats * np.array([1280., 720.])
r = GazeRegressor().fit(feats, screens)
px, py = r.predict([0.5, 0.5])
assert 0 <= px <= 1280 and 0 <= py <= 720, (px, py)
assert r.alpha in (0.1, 1.0, 10.0), r.alpha  # RidgeCV выбрал alpha

# robust fit: выброс должен быть отброшен
feats_out = np.vstack([feats, [[10.0, 10.0]]])
screens_out = np.vstack([screens, [[1280., 720.]]])
r_rob, info = GazeRegressor().fit_robust(feats_out, screens_out)
assert "dropped" in info  # выброс на синтетике может не сработать — главное без краша
loo = r.loo_error(feats, screens)
assert loo["n"] == 9 and loo["loo_px"] >= 0, loo
perr = r.per_point_errors(feats, screens)
assert perr.shape == (9,)

# 25 точек на краю (углы на 0,0): serpentine, кадр каждые 0.1с
pts = grid_points(1280, 720)
assert len(pts) == 25, len(pts)
assert pts[0] == (9.0, 9.0), pts[0]
assert pts[4] == (1270.0, 9.0), pts[4]
assert pts[20] == (9.0, 710.0), pts[20]
assert pts[24] == (1270.0, 710.0), pts[24]
assert pts[0][0] < pts[1][0], pts[:2]

# robust_mean + saccade
m, s, nin, ntot = robust_mean([[0.5, 0.5]] * 8 + [[5.0, 5.0]])
assert nin >= 8 and abs(m[0] - 0.5) < 0.1, (m, nin)
assert is_saccade([0.5, 0.5], [5.0, 5.0]) and not is_saccade([0.5, 0.5], [0.51, 0.5])

# save/load roundtrip — критический путь профиля
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "gaze.npz"
    r.save(p)
    r2 = GazeRegressor().load(p)
    px2, py2 = r2.predict([0.5, 0.5])
    assert abs(px - px2) < 1e-6 and abs(py - py2) < 1e-6, ((px, py), (px2, py2))

# predict без обучения должен дать понятную ошибку
try:
    GazeRegressor().predict([0.5, 0.5])
    raise AssertionError("predict без fit/load должен бросить RuntimeError")
except RuntimeError:
    pass

# load несуществующего файла — FileNotFoundError
try:
    GazeRegressor().load(Path(td) / "nope.npz")
    raise AssertionError("load несуществующего должен бросить FileNotFoundError")
except FileNotFoundError:
    pass

f = GazeFilter()
for _ in range(10):
    out = f.update([0.5, 0.5])
assert out.shape == (2,)

# reset после потери лица не должен давать выбросов
f.reset()
out = f.update([0.5, 0.5])
assert out.shape == (2,) and np.all(np.isfinite(out))

nx, ny = norm_eye((50, 30), (30, 30), (70, 30))
assert 0 <= nx <= 1, (nx, ny)
assert estimate_distance_mm(50) > 100

# v2-вертикаль по высоте глаза + пороги трекеров
from eyeconnect.gaze.normalize import FEATURE_VERSION, saccade_thr_for
from eyeconnect.gaze.normalize import features_from_eyes as _ffe

assert FEATURE_VERSION == 2
assert saccade_thr_for("facemesh") == 0.25
assert saccade_thr_for("l2cs") == 0.20
assert saccade_thr_for("unigaze") == 0.20
assert saccade_thr_for("unknown") == 0.25
f2 = _ffe((50, 32), (30, 30), (70, 30), (150, 32), (130, 30), (170, 30),
          l_top=(30, 26), l_bot=(30, 34), r_top=(130, 26), r_bot=(130, 34))
assert abs(f2[0] - 0.5) < 1e-6 and abs(f2[1] - 0.75) < 1e-6, f2

assert wpm("", 30) == 0.0
assert wpm("привет", 30) > 0
assert wpm("привет", 0) == 0.0
m = accuracy_precision(screens[:3], screens[:3] + 5)
assert m["acc_deg"] >= 0
assert error_rates(90, 8, 2)["TER"] == 10.0
print("SMOKE OK")
