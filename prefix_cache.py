"""Bounded, longest-matching-prefix cache for one model and adapter instance."""
from collections import OrderedDict
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache


def sphere_centroids(dim, bits):
    """Lloyd-Max iteration on a quadrature grid for a rotated unit vector."""
    grid = (np.arange(65536) + 0.5) / 32768 - 1
    density = (1 - grid**2) ** ((dim - 3) / 2)
    cdf = np.cumsum(density)
    levels = 2**bits
    centers = np.interp((np.arange(levels) + 0.5) / levels, cdf / cdf[-1], grid)
    for _ in range(512):
        labels = np.searchsorted((centers[1:] + centers[:-1]) / 2, grid)
        updated = np.bincount(labels, density * grid) / np.bincount(labels, density)
        if np.max(np.abs(updated - centers)) < 1e-9:
            return updated
        centers = updated
    raise RuntimeError("Scalar codebook did not converge")


class Dense:
    table_bytes = 0

    def encode(self, x):
        return (mx.contiguous(x),)

    def decode(self, parts, dtype):
        # Independent array object lets the request extend its local KVCache.
        return mx.array(parts[0])


class Rotated3:
    """Three-bit MSE stage of TurboQuant v1, for immutable prefix snapshots."""
    def __init__(self, dim, seed=42):
        if dim % 8:
            raise ValueError("The 3-bit packer needs head dimensions divisible by 8")
        q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(dim, dim)))
        self.rotation = mx.array((q * np.sign(np.diag(r))).astype(np.float32))
        self.centers = mx.array(sphere_centroids(dim, 3).astype(np.float32))
        self.bounds = (self.centers[:-1] + self.centers[1:]) / 2
        self.shifts = mx.arange(8, dtype=mx.uint32) * 3
        mx.eval(self.rotation, self.centers, self.bounds, self.shifts)
        self.table_bytes = sum(a.nbytes for a in (self.rotation, self.centers, self.bounds, self.shifts))

    def encode(self, x):
        x = x.astype(mx.float32)
        norms = mx.linalg.norm(x, axis=-1, keepdims=True)
        rotated = (x / mx.maximum(norms, 1e-30)) @ self.rotation
        indices = mx.sum(rotated[..., None] > self.bounds, axis=-1).astype(mx.uint32)
        groups = indices.reshape(*indices.shape[:-1], -1, 8)
        words = mx.sum(groups << self.shifts, axis=-1)
        octets = mx.stack([words, words >> 8, words >> 16], axis=-1).astype(mx.uint8)
        return octets, norms.astype(mx.float16)

    def decode(self, parts, dtype):
        packed, norms = parts
        octets = packed.astype(mx.uint32)
        word = octets[..., 0] | (octets[..., 1] << 8) | (octets[..., 2] << 16)
        codes = (word[..., None] >> self.shifts) & 7
        codes = codes.reshape(*codes.shape[:-2], -1)
        rotated = self.centers[codes]
        return ((rotated @ self.rotation.T) * norms.astype(mx.float32)).astype(dtype)


@dataclass
class Snapshot:
    layers: list
    dtype: object
    nbytes: int


class PrefixCache:
    def __init__(self, budget_bytes, codec):
        if budget_bytes < 0:
            raise ValueError("Cache budget must be nonnegative")
        self.budget = budget_bytes
        self.codec = codec
        self.entries = OrderedDict()
        self.payload_bytes = 0

    def lookup(self, tokens):
        best = max((key for key in self.entries
                    if len(key) < len(tokens) and tokens[:len(key)] == key),
                   key=len, default=None)
        if best is None:
            return 0, None
        snap = self.entries[best]
        self.entries.move_to_end(best)
        layers = []
        for keys, values in snap.layers:
            layer = KVCache()
            layer.keys = self.codec.decode(keys, snap.dtype)
            layer.values = self.codec.decode(values, snap.dtype)
            layer.offset = len(best)
            layers.append(layer)
        return len(best), layers

    def store(self, tokens, cache):
        if not tokens or tokens in self.entries:
            return
        layers = []
        nbytes = 0
        for layer in cache:
            if layer.offset != len(tokens):
                raise ValueError("Snapshot token count differs from KV offset")
            k = layer.keys[..., :layer.offset, :]
            v = layer.values[..., :layer.offset, :]
            pair = (self.codec.encode(k), self.codec.encode(v))
            nbytes += sum(a.nbytes for parts in pair for a in parts)
            layers.append(pair)
        if nbytes + self.codec.table_bytes > self.budget:
            return
        mx.eval(layers)
        while self.payload_bytes + nbytes + self.codec.table_bytes > self.budget:
            _, evicted = self.entries.popitem(last=False)
            self.payload_bytes -= evicted.nbytes
        self.entries[tokens] = Snapshot(layers, k.dtype, nbytes)
        self.payload_bytes += nbytes
