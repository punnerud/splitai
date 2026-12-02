"""Tests for the encrypted (FHE) split.

`FheCrossCheck` compares the numpy server against the Rust reference on a
request that tfhe-rs really encrypted. Generate the vectors first:

    cd wasm && cargo test --release
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest import SkipTest

import numpy as np
from django.test import TestCase

from . import fhe_runtime
from .models import SharedModel, User

VECTORS = Path(__file__).resolve().parent.parent / "wasm" / "target" / "fhe_vectors"


class FheCrossCheck(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not (VECTORS / "request.bin").exists():
            raise SkipTest("run `cargo test --release` in wasm/ to create the vectors")
        cls.head = json.loads((VECTORS / "head.json").read_text())
        cls.split = json.loads((VECTORS / "split.json").read_text())
        cls.request_ct = (VECTORS / "request.bin").read_bytes()
        cls.response_ct = (VECTORS / "response.bin").read_bytes()

    def test_quantization_matches_rust(self):
        public, private = fhe_runtime.split_head(self.head)
        rust_pub, rust_priv = self.split["public"], self.split["private"]
        self.assertEqual(public["delta_log"], rust_pub["delta_log"])
        self.assertEqual(public["act_max_q"], rust_pub["act_max_q"])
        self.assertAlmostEqual(public["act_scale"] / rust_pub["act_scale"], 1.0, places=12)
        self.assertAlmostEqual(public["out_scale"] / rust_pub["out_scale"], 1.0, places=12)
        self.assertEqual(private["w2q"].ravel().tolist(), rust_priv["w2q"])
        self.assertEqual(private["b2q"].tolist(), rust_priv["b2q"])

    def test_ciphertext_is_byte_identical_to_tfhe_rs(self):
        _, private = fhe_runtime.split_head(self.head)
        self.assertEqual(fhe_runtime.linear_eval(private, self.request_ct), self.response_ct)

    def test_endpoints(self):
        owner = User.objects.create(name="alice")
        model = SharedModel.objects.create(
            owner=owner, name="m", classes=["a", "b", "c"], feat_dim=32,
            hidden=self.head["hidden"], weights=self.head,
        )
        meta = self.client.get(f"/api/fhe/model?model_id={model.id}").json()
        self.assertEqual(meta["class_names"], ["a", "b", "c"])
        self.assertNotIn("w2", meta)
        self.assertNotIn("w2q", meta)
        self.assertNotIn("b2", meta)

        r = self.client.post(
            f"/api/fhe/infer?model_id={model.id}",
            data=self.request_ct, content_type="application/octet-stream",
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, self.response_ct)
        self.assertIn("X-Server-Ms", r.headers)

        bad = self.client.post(
            f"/api/fhe/infer?model_id={model.id}",
            data=b"short", content_type="application/octet-stream",
        )
        self.assertEqual(bad.status_code, 400)


class FheQuantization(TestCase):
    def test_integer_head_tracks_the_float_head(self):
        rng = np.random.default_rng(0)
        feat, hidden, classes = 32, 24, 4
        head = {
            "feat": feat, "hidden": hidden, "classes": classes,
            "w1": rng.normal(0, 0.4, hidden * feat).tolist(),
            "b1": rng.normal(0, 0.1, hidden).tolist(),
            "w2": rng.normal(0, 0.5, classes * hidden).tolist(),
            "b2": rng.normal(0, 0.1, classes).tolist(),
        }
        public, private = fhe_runtime.split_head(head)
        w1 = np.array(head["w1"]).reshape(hidden, feat)
        w2 = np.array(head["w2"]).reshape(classes, hidden)
        for _ in range(200):
            x = np.abs(rng.normal(size=feat))
            x /= np.linalg.norm(x)
            a = np.maximum(w1 @ x + head["b1"], 0.0)
            q = np.rint(a * public["act_scale"])
            self.assertLessEqual(q.max(), public["act_max_q"])  # the bound holds
            z = (private["w2q"] @ q.astype(np.int64) + private["b2q"]) / public["out_scale"]
            np.testing.assert_allclose(z, w2 @ a + head["b2"], atol=0.03)
