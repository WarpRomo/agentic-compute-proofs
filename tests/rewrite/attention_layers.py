"""A small program for tools/rewrite.py: eight layers in a loop, in 16-bit numbers. Each averages 64 rows of values with softmax weights, written out by hand.
    python tools/rewrite.py tests/rewrite/attention_layers.py tests/questions/divide_at_the_end.py"""

import jax
import jax.numpy as jnp


def average(score, value):
    weight = jnp.exp(score - jnp.max(score))
    return jnp.sum(weight / jnp.sum(weight) * value)


def program(score, value):
    def layer(score, scale):
        answer = jax.vmap(average)(score * scale, value)
        return jnp.tanh(score + answer[:, None]), answer.mean()

    return jax.lax.scan(layer, score, jnp.linspace(0.5, 2, 8, dtype=score.dtype))


def inputs():
    a, b = jax.random.split(jax.random.key(0))
    return jax.random.normal(a, (64, 512), jnp.float16), jax.random.normal(b, (64, 512), jnp.float16)
