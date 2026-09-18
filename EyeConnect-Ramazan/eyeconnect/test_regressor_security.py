"""Фаза 2: загрузка профилей без pickle + валидация содержимого."""
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest

from eyeconnect.gaze.regressor import GazeRegressor, RBFMapper, load_mapper


def _fit_poly(tmp):
    rng = np.random.default_rng(0)
    feats = rng.random((9, 2))
    screens = feats * np.array([1280.0, 720.0])
    m = GazeRegressor().fit(feats, screens)
    p = Path(tmp) / "gaze.npz"
    m.save(p)
    return p


def test_poly_roundtrip_still_works(tmp_path):
    p = _fit_poly(tmp_path)
    m2 = load_mapper(p)
    assert isinstance(m2, GazeRegressor)
    x, y = m2.predict([0.5, 0.5])
    assert 0 <= x <= 1280 and 0 <= y <= 720


def test_rbf_roundtrip_still_works(tmp_path):
    rng = np.random.default_rng(1)
    feats = rng.random((9, 2))
    screens = feats * np.array([1280.0, 720.0])
    m = RBFMapper().fit(feats, screens)
    p = tmp_path / "rbf.npz"
    m.save(p)
    m2 = load_mapper(p)
    assert isinstance(m2, RBFMapper)


def test_pickle_payload_rejected(tmp_path):
    p = tmp_path / "evil.npz"
    with open(p, "wb") as f:
        pickle.dump({"centers": [[0, 0]]}, f)
    with pytest.raises(RuntimeError):
        load_mapper(p)
    with pytest.raises(RuntimeError):
        RBFMapper().load(p)


def test_rbf_validation_rejects_bad_content(tmp_path):
    rng = np.random.default_rng(2)
    feats = rng.random((9, 2))
    screens = feats * np.array([1280.0, 720.0])
    m = RBFMapper().fit(feats, screens)
    base = tmp_path / "rbf.npz"
    m.save(base)
    d = dict(np.load(base, allow_pickle=False))

    def write_bad(key, value):
        d2 = dict(d)
        d2[key] = value
        p = tmp_path / f"bad_{key}.npz"
        np.savez(p, **d2)
        with pytest.raises(RuntimeError):
            RBFMapper().load(p)

    write_bad("centers", np.full((9, 2), np.nan))
    write_bad("targets", np.full((9, 2), np.inf))
    write_bad("sigma", np.array(-1.0))
    write_bad("centers", np.zeros((2, 2)))
    write_bad("centers", np.zeros((9, 3)))


def test_unknown_kind_rejected(tmp_path):
    p = _fit_poly(tmp_path)
    d = dict(np.load(p, allow_pickle=False))
    d["kind"] = np.array("svm")
    evil = tmp_path / "kind.npz"
    np.savez(evil, **d)
    with pytest.raises(RuntimeError):
        load_mapper(evil)


def test_poly_validation_rejects_inf(tmp_path):
    p = _fit_poly(tmp_path)
    d = dict(np.load(p, allow_pickle=False))
    d["coef_x"] = np.full_like(d["coef_x"], np.inf)
    evil = tmp_path / "poly_inf.npz"
    np.savez(evil, **d)
    with pytest.raises(RuntimeError):
        GazeRegressor().load(evil)
