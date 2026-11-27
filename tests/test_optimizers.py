"""Checks for the optimizer code. Run: pytest -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import optim_viz as ov  # noqa: E402


def numeric_grad(f, p, h=1e-6):
    p = np.asarray(p, float)
    return np.array([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in np.eye(2)])


def test_beale_gradient_matches_finite_differences():
    for p in [(1.0, 1.4), (3.0, 0.5), (-0.3, 0.8), (2.2, -1.1)]:
        assert np.allclose(ov.beale_grad(np.array(p)), numeric_grad(ov.beale, p), rtol=1e-5, atol=1e-5)


def test_beale_minimum():
    assert abs(ov.beale((3.0, 0.5))) < 1e-12
    assert np.allclose(ov.beale_grad(np.array([3.0, 0.5])), 0)


def test_saddle_gradient():
    assert np.allclose(ov.saddle_grad(np.array([1.0, 2.0])), [2.0, -4.0])


def test_every_optimizer_solves_a_quadratic():
    grad = lambda p: 2 * p  # f = ||p||^2, minimum at 0
    lrs = {"SGD": 0.1, "Momentum": 0.05, "NAG": 0.05, "Adagrad": 0.5, "RMSprop": 0.05, "Adam": 0.1}
    for name, fn in ov.METHODS.items():
        path = fn(grad, (1.0, -1.5), lrs[name], 500)
        assert np.linalg.norm(path[-1]) < 0.05, name


def test_sgd_one_step():
    path = ov.sgd(lambda p: 2 * p, (1.0, 1.0), 0.1, 1)
    assert np.allclose(path[1], [0.8, 0.8])


def test_aggmo_matches_reference():
    """The Keras AggMo optimizer in deep_learning.py must match a NumPy implementation."""
    try:
        import keras
    except ImportError:
        import pytest
        pytest.skip("keras not installed")
    src = open(os.path.join(os.path.dirname(ov.__file__), "deep_learning.py")).read()
    ns = {"keras": keras, "np": np}
    exec(src[src.index("class AggMo"):src.index("keras.utils.set_random_seed(SEED)\nm = mlp")], ns)
    opt = ns["AggMo"](learning_rate=0.1)
    w = keras.Variable(np.array([1.0, -2.0], dtype="float32"))
    for _ in range(5):
        opt.apply_gradients([(keras.ops.convert_to_tensor(2 * w.numpy()), w)])
    x, vs = np.array([1.0, -2.0]), [np.zeros(2)] * 3
    for _ in range(5):
        vs = [b * v - 0.1 * 2 * x for b, v in zip((0.0, 0.9, 0.99), vs)]
        x = x + sum(vs) / 3
    assert np.allclose(w.numpy(), x, atol=1e-5)
