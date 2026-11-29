"""Regression tests with tiny, local MLX tensors. No downloads required."""
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen2 import Model, ModelArgs

from benchmark import teacher_loss
from engine import Engine
from prefix_cache import Dense, PrefixCache, Rotated3


def layer(length, dim=8):
    arr = mx.arange(length * dim, dtype=mx.float16).reshape(1, 1, length, dim)
    cache = KVCache()
    cache.update_and_fetch(arr, -arr)
    mx.eval(cache.state)
    return cache


class PrefixTests(unittest.TestCase):
    def test_longest_proper_prefix_and_lru(self):
        bytes_per_token = 2 * 8 * 2  # K and V, one eight-dimensional FP16 head
        store = PrefixCache(5 * bytes_per_token, Dense())
        store.store((1, 2), [layer(2)])
        store.store((1, 2, 3), [layer(3)])
        self.assertEqual(store.payload_bytes, store.budget)
        self.assertEqual(store.lookup((1, 2, 3, 4))[0], 3)
        self.assertEqual(store.lookup((1, 2, 3))[0], 2)  # make shorter entry most recent
        store.store((8, 9), [layer(2)])
        self.assertEqual(set(store.entries), {(1, 2), (8, 9)})
        self.assertEqual(store.payload_bytes, 4 * bytes_per_token)
        self.assertEqual(store.lookup((1, 8, 2)), (0, None))
        store.store(tuple(range(6)), [layer(6)])  # oversize entry cannot evict useful ones
        self.assertEqual(set(store.entries), {(1, 2), (8, 9)})

    def test_dense_snapshot_independent_of_writes_to_source_and_branches(self):
        original = layer(3)
        keys = np.array(original.keys[..., :3, :]).copy()
        store = PrefixCache(1 << 16, Dense())
        store.store((1, 2, 3), [original])
        original.keys[..., 0, :] = 29
        first = store.lookup((1, 2, 3, 9))[1][0]
        np.testing.assert_array_equal(np.array(first.keys), keys)
        first.update_and_fetch(mx.full((1, 1, 1, 8), 3, dtype=mx.float16),
                               mx.full((1, 1, 1, 8), 5, dtype=mx.float16))
        first.values[..., 1, :] = 51
        mx.eval(original.state, first.state)
        second = store.lookup((1, 2, 3, 4))[1][0]
        self.assertEqual(second.offset, 3)
        np.testing.assert_array_equal(np.array(second.keys), keys)
        np.testing.assert_array_equal(np.array(second.values), -keys)

    def test_rotated_bytes_and_reconstruction_against_numpy(self):
        rng = np.random.default_rng(53)
        values = rng.normal(size=(1, 2, 7, 16)).astype(np.float16)
        values[0, 0, 0, :] = 0
        codec = Rotated3(16)
        octets, norms = codec.encode(mx.array(values))
        rot, centers, bounds = map(np.array, (codec.rotation, codec.centers, codec.bounds))
        magnitudes = np.linalg.norm(values.astype(np.float32), axis=-1, keepdims=True)
        uv = values / np.maximum(magnitudes, 1e-30)
        codes = np.searchsorted(bounds, uv @ rot)
        np.testing.assert_array_equal(np.unique(codes), np.arange(8))
        groups = codes.reshape(*codes.shape[:-1], 2, 8)
        words = np.sum(groups * (8 ** np.arange(8)), axis=-1)
        expected = np.stack([(words >> shift) & 255 for shift in (0, 8, 16)], axis=-1)
        np.testing.assert_array_equal(np.array(octets), expected)
        np.testing.assert_array_equal(np.array(norms), magnitudes.astype(np.float16))
        reconstructed = codec.decode((octets, norms), mx.float16)
        decoded = (centers[codes] @ rot.T) * magnitudes.astype(np.float16)
        np.testing.assert_allclose(np.array(reconstructed), decoded, atol=0.002, rtol=0.001)
        self.assertEqual(octets.nbytes + norms.nbytes, values.size * 3 // 8 + len(values.flatten()) // 16 * 2)

    def test_shared_table_and_norms_fit_budget_exactly(self):
        codec = Rotated3(16)
        single = 2 * 3 * (16 * 3 // 8 + 2)  # K/V, three tokens, packed data plus FP16 norm
        for spare in (-1, 0):
            store = PrefixCache(codec.table_bytes + single + spare, codec)
            store.store((1, 2, 3), [layer(3, 16)])
            self.assertEqual(store.payload_bytes, single if spare == 0 else 0)
        hit = store.lookup((1, 2, 3, 7))[1][0]
        self.assertEqual(hit.keys.dtype, mx.float16)
        self.assertEqual(hit.keys.shape, (1, 1, 3, 16))


class TinyTokenizer:
    eos_token_ids = set()

    def decode(self, ids):
        return " ".join(map(str, ids))


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.random.seed(41)
        args = ModelArgs(model_type="qwen2", hidden_size=64, num_hidden_layers=2,
                         intermediate_size=80, num_attention_heads=2, num_key_value_heads=1,
                         rms_norm_eps=1e-6, vocab_size=48, tie_word_embeddings=False,
                         max_position_embeddings=128)
        cls.model = Model(args)
        cls.model.eval()
        mx.eval(cls.model.parameters())

    def engine(self):
        with patch("engine.load", return_value=(self.model, TinyTokenizer())):
            return Engine("tiny", chunk=3)

    def test_two_branch_generations_match_upstream_token_ids(self):
        engine = self.engine()
        prefix = [0, 3, 2, 15, 4, 5, 4]
        branches = (prefix + [2, 1], prefix + [6, 3, 8], prefix + [2, 1])
        for i, prompt in enumerate(branches):
            result = engine.generate(prompt, 8, prefix_length=len(prefix) if i == 0 else 0)
            expected = [int(t) for t, _ in generate_step(mx.array(prompt), self.model, max_tokens=8)]
            self.assertEqual(result["tokens"], expected)
            self.assertEqual(result["reused_tokens"], len(prefix) if i else 0)

    def test_teacher_loss_uses_next_token_alignment(self):
        engine = self.engine()
        prompt, target = [2, 5, 1, 7, 4], [3, 1, 7, 2]
        joint = self.model(mx.array([prompt + target[:-1]]))[:, len(prompt)-1:, :]
        native = nn.losses.cross_entropy(joint, mx.array([target]), reduction="mean").item()
        loss, _ = teacher_loss(engine, prompt, target)
        engine.generate(prompt, 1, prefix_length=3)
        cached_loss, reused = teacher_loss(engine, prompt, target)
        self.assertAlmostEqual(loss, native, places=5)
        self.assertAlmostEqual(cached_loss, native, places=5)
        self.assertEqual(reused, 3)


if __name__ == "__main__":
    unittest.main()
