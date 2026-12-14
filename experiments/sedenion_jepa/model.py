"""A position-local research adapter using JCube's existing regularizers.

The 32-dimensional input/output maps and scalar path are the Sed13 maps.
Only the two central products change for the direct-sum and sign controls.
"""

import math
from functools import cache

import torch
from sed11.trial import gamma
from sed13.operator import BASE, UNITS, bar, left_blocks, mul, rotation, tensor, unit
from torch.nn import functional as F

from event_jepa_cube.regularizers import NormReg, SACReg, WeakSIGReg

TOPOLOGIES = ("ordered", "split", "random", "static")
REGULARIZERS = {"none": 0.0, "norm": 0.001, "weak": 0.0001, "sac": 0.00001}


@cache
def safe_table(width, randomized, seed, dtype):
    # A table first requested during inference must remain usable by autograd.
    # Clone under disabled inference mode even if Sed13's own cache contains an
    # inference tensor created earlier by another caller.
    with torch.inference_mode(False):
        return tensor(width, randomized, seed, dtype).clone()


@cache
def safe_gamma():
    with torch.inference_mode(False):
        return gamma().clone()


def last(x):
    return safe_gamma() * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5))


def prepared(weights, topology, seed):
    if weights.numel() != BASE + 6 * 31 + 32 * 31 // 2:
        raise ValueError("expected 7594 trainable coefficients")
    a, c = weights[:BASE].view(2, UNITS, 18, 32)
    gains = weights[BASE : BASE + UNITS * 31].view(UNITS, 31)
    angles = weights[BASE + gains.numel() :]
    frame = rotation(angles, 32)
    base = safe_table(32, False, seed, weights.dtype)
    middle = safe_table(32, topology == "random", seed, weights.dtype)
    a = left_blocks(bar(a @ frame.T), base) @ frame
    c = frame.T @ left_blocks(c.transpose(0, 1) @ frame.T, base)
    return a.transpose(1, 2).reshape(UNITS * 32, 576), c.transpose(1, 2).reshape(576, UNITS * 32), gains, middle


def correction(batch, weights, topology, seed):
    """Return the final hidden state and unnormalized 32D value features."""
    if topology not in TOPOLOGIES:
        raise ValueError(topology)
    x, y, value, scale, post, _target = batch
    a, c, gains, product = prepared(weights, topology, seed)
    z = (F.linear(value, a) / 24).unflatten(-1, (UNITS, 32))
    if topology == "static":
        result = z
    else:
        p = unit(F.linear(x, a).unflatten(-1, (UNITS, 32)))
        q = unit(F.linear(y, a).unflatten(-1, (UNITS, 32)))
        if topology == "split":
            half = safe_table(16, False, seed, weights.dtype)
            # The global p and q normalizations remain identical in all arms.
            result = torch.cat(
                [mul(q[..., i : i + 16], mul(p[..., i : i + 16], z[..., i : i + 16], half), half) for i in (0, 16)],
                dim=-1,
            )
        else:
            result = mul(q, mul(p, z, product), product)
    hidden = torch.cat((z[..., :1], gains * result[..., 1:]), dim=-1)
    output = F.linear(hidden.flatten(-2), c)
    return last(post + scale * output), z


def build_regularizer(name, seed):
    if name == "none":
        return None
    if name == "norm":
        return NormReg()
    if name == "sac":
        return SACReg(eps=1e-4)
    if name == "weak":
        regularizer = WeakSIGReg(sketch_dim=8)
        # Fix the sketch independently of minibatch shuffling and the global RNG.
        generator = torch.Generator().manual_seed(314159 + seed)
        regularizer._sketch_matrix = torch.randn(8, 32, generator=generator) / math.sqrt(32)
        regularizer._sketch_dim_source = 32
        return regularizer
    raise ValueError(name)


def penalty(regularizer, values):
    if regularizer is None:
        return values.new_zeros(())
    return regularizer.compute_loss(values.reshape(-1, 32))


def mlp_forward(batch, model):
    x, y, value, scale, post, _target = batch
    # A position-local scalar summarizes the agreement of the two depth keys.
    depth_similarity = (x * y).mean(-1)
    prediction = model(value, depth_similarity)
    return last(post + scale * (prediction - value))
