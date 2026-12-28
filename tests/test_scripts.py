"""The scripts load, and the pieces that need optional packages run, in the environment a reader gets."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


@pytest.mark.parametrize("name", sorted(p.stem for p in SCRIPTS.glob("*.py")))
def test_script_loads(name):
    importlib.import_module(name)


def test_lightgbm_fits():
    from evaluate import fit_lightgbm, lgbm_features

    rng = np.random.default_rng(0)
    x, static = rng.gamma(1, 1, (4, 3000, 7)).astype(np.float32), rng.normal(size=(4, 3)).astype(np.float32)
    r = SimpleNamespace(q=(x[..., 0] * 0.5).astype(np.float32))
    F = lgbm_features(x, static)
    g = fit_lightgbm(r, F, np.ones(3000, bool), np.arange(3))
    assert np.corrcoef(g.predict(F[3]), r.q[3])[0, 1] > 0.8
