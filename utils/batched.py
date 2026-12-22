"""Chunked evaluation of a per-sample function under jax.vmap.

jexplore evaluates the log-likelihood of all chains with a single jax.vmap. With large
bases (e.g. ECORR as a GP in stock discovery: one column per observing epoch) the
vmapped computation can exceed the GPU memory. batched_vmap(f, n) returns a function
equal to f for one sample, whose vmap evaluates the samples in chunks of n
(jax.lax.map over jax.vmap of each chunk), so the peak memory scales with n instead of
the number of chains. No change to jexplore is needed.
"""

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap


def batched_vmap(f, batch_size):
    """f: function of one array argument (one sample). batch_size None/0: return f."""
    if not batch_size:
        return f
    batch_size = int(batch_size)
    vf = jax.vmap(f)

    @custom_vmap
    def g(u):
        return f(u)

    @g.def_vmap
    def _rule(axis_size, in_batched, u):
        (u_batched,) = in_batched
        if not u_batched:                                  # same sample for every entry
            y = f(u)
            return jnp.broadcast_to(y, (axis_size,) + jnp.shape(y)), True
        n = u.shape[0]
        nchunk = -(-n // batch_size)
        pad = nchunk * batch_size - n
        if pad:                                            # pad with copies of the first sample
            u = jnp.concatenate([u, jnp.broadcast_to(u[:1], (pad,) + u.shape[1:])])
        y = jax.lax.map(vf, u.reshape((nchunk, batch_size) + u.shape[1:]))
        return y.reshape((nchunk * batch_size,) + y.shape[2:])[:n], True

    return g
