"""pytest numpre-py/python_tests  (after `maturin develop --release` or installing the wheel)"""
import numpy as np
import pytest

import numpre


def test_zero_copy_in_and_out():
    x = np.arange(12, dtype=np.float64).reshape(3, 4)
    a = numpre.asarray(x)                 # no copy: views NumPy's buffer
    assert a.is_borrowed and a.shape == [3, 4]
    back = np.asarray(a)                 # no copy: buffer protocol export
    assert np.shares_memory(back, x)
    assert not back.flags.writeable      # copy-on-write guarantee preserved
    t = np.asarray(a.T)
    assert np.shares_memory(t, x) and np.array_equal(t, x.T)


def test_strided_and_negative_stride_inputs():
    x = np.arange(60, dtype=np.float64).reshape(6, 10)
    for v in (x[::2, 1::3], x[::-1], x.T, x[:, ::-1][1:4]):
        a = numpre.asarray(v)
        assert np.array_equal(np.asarray(a), v)
        assert np.isclose(a.sum(), v.sum())


def test_ops_match_numpy():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((300, 200)), rng.standard_normal(200)
    A, B = numpre.asarray(a), numpre.asarray(b)
    np.testing.assert_allclose(np.asarray(A * B + 1.0), a * b + 1.0)
    np.testing.assert_allclose(np.asarray(2.0 - A), 2.0 - a)
    np.testing.assert_allclose(np.asarray(numpre.fma(A, B, A)), a * b + a)
    np.testing.assert_allclose(np.asarray(A.sum(axis=0)), a.sum(axis=0))
    np.testing.assert_allclose(np.asarray(A.sum(axis=1)), a.sum(axis=1))
    m = rng.standard_normal((200, 150))
    np.testing.assert_allclose(np.asarray(A @ m), a @ m, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.asarray(A.T @ a), a.T @ a, rtol=1e-10, atol=1e-10)


def test_errors():
    a = numpre.asarray(np.ones((3, 4)))
    with pytest.raises(ValueError):
        a + np.ones(5)
    with pytest.raises(ValueError):
        a @ np.ones((5, 2))


def test_buffer_lifetime():
    a = numpre.asarray(np.arange(1000, dtype=np.float64))
    import gc; gc.collect()              # source array has no Python ref left
    assert a.sum() == 499500.0           # buffer kept alive by numpre


def test_math_functions():
    x = np.linspace(0.01, 4.0, 200_001)
    a = numpre.asarray(x)
    for name, ref in (("exp", np.exp), ("log", np.log), ("sqrt", np.sqrt), ("tanh", np.tanh)):
        np.testing.assert_allclose(np.asarray(getattr(a, name)()), ref(x), rtol=1e-12)
    assert isinstance(numpre.backends(), tuple)
