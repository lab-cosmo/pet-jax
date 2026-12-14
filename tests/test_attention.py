"""The smooth attention cutoff (`Attention.smooth_cutoff`).

Whole-model parity is `test_predictions.py`'s job; here the weight function is
pinned, with its gradients, to `metatrain`'s `smooth_cutoff_attention` on
stored random inputs that include padded keys, an atom without neighbors and a
key in the cutoff tail that the scores prefer over all others.
"""

import numpy as np
import jax
import jax.numpy as jnp

import pytest

from petjax.model import Attention, smooth_cutoff_weights


@pytest.fixture
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def test_smooth_cutoff_weights_match_metatrain(assets_dir, x64):
    data = np.load(assets_dir / "predictions" / "smooth_cutoff_weights.npz")
    logits, factors = jnp.asarray(data["logits"]), jnp.asarray(data["factors"])

    def probed(logits, factors):
        return jnp.sum(smooth_cutoff_weights(logits, factors) * data["probe"])

    d_logits, d_factors = jax.grad(probed, argnums=(0, 1))(logits, factors)
    np.testing.assert_allclose(
        smooth_cutoff_weights(logits, factors), data["weights"], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(d_logits, data["d_logits"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(d_factors, data["d_factors"], rtol=1e-12, atol=1e-14)


def test_smooth_cutoff_token_ignores_its_own_factor():
    """A neighbor's own cutoff factor does not enter its own features."""
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (2, 5, 16))
    mask = jnp.ones((2, 5))
    cutoffs = jnp.array([[1.0, 0.9, 0.5, 0.2, 1.0]] * 2)
    moved = cutoffs.at[:, 2].set(0.05)

    module = Attention(num_heads=4, smooth_cutoff=True)
    params = module.init(key, x, cutoffs, mask)
    before = module.apply(params, x, cutoffs, mask)
    after = module.apply(params, x, moved, mask)
    np.testing.assert_allclose(before[:, 2], after[:, 2], rtol=1e-6)
    assert not np.allclose(before[:, 0], after[:, 0], rtol=1e-3)
