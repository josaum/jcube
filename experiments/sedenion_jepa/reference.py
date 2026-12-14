"""Float64 recursive reconstruction of the four structured topologies."""

import numpy as np
from sed13.reference import conjugate, norm, product, rms


def random_product(a, b, seed):
    """Build a randomized sign table from recursive basis multiplication."""
    d = a.shape[-1]
    basis = np.eye(d)
    signs = np.array([[round(product(basis[i], basis[j])[i ^ j]) for j in range(d)] for i in range(d)])
    rng = np.random.default_rng(130939 + seed)
    for i in range(1, d):
        for j in range(i + 1, d):
            k = i ^ j
            if k > j and rng.integers(2):
                for x, y in ((i, j), (j, k), (k, i)):
                    signs[x, y] *= -1
                    signs[y, x] *= -1
    indices = np.arange(d)
    return np.stack(
        [np.sum(a[..., indices] * b[..., indices ^ k] * signs[indices, indices ^ k], axis=-1) for k in range(d)],
        axis=-1,
    )


def corrected(weights, topology, seed, h10, h20, h30, gamma):
    weights = weights.astype("float64")
    a, c = weights[:6912].reshape(2, 6, 18, 32)
    gains = weights[6912 : 6912 + 6 * 31].reshape(6, 31)
    skew = np.zeros((32, 32))
    skew[np.triu_indices(32, 1)] = weights[6912 + gains.size :]
    skew -= skew.T
    frame = np.linalg.solve(np.eye(32) - skew, np.eye(32) + skew)

    def encode(values):
        blocks = values.reshape(-1, 1, 18, 32) @ frame.T
        return product(conjugate(a @ frame.T)[None], blocks).sum(2)

    h10, h20, h30 = [h.astype("float64") for h in (h10, h20, h30)]
    x, y, v = h10 / rms(h10), (h20 - h10) / rms(h20 - h10), h30 / rms(h30)
    z = encode(v) / 24
    if topology == "static":
        result = z
    else:
        p, q = norm(encode(x)), norm(encode(y))
        if topology == "ordered":
            result = product(q, product(p, z))
        elif topology == "split":
            result = np.concatenate(
                [product(q[..., i : i + 16], product(p[..., i : i + 16], z[..., i : i + 16])) for i in (0, 16)], axis=-1
            )
        elif topology == "random":
            result = random_product(q, random_product(p, z, seed), seed)
        else:
            raise ValueError(topology)
    hidden = np.concatenate((z[..., :1], gains * result[..., 1:]), axis=-1)
    out = product((c @ frame.T)[None], hidden[:, :, None, :]).sum(1) @ frame
    post = h30 + rms(h30) * out.reshape(-1, 576)
    return post / rms(post) * gamma
