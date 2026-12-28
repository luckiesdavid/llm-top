import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from llm_top_kv import GIB, plan


class CachePlanTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.json"
        self.policy = self.root / "kv.yaml"
        self.model = dict(num_attention_heads=16, num_key_value_heads=2,
                          head_dim=256, num_hidden_layers=12,
                          max_position_embeddings=262144)
        self.defaults = dict(context=131072, parallel=4, reserve_percent=25,
                             ceiling_gib=48)

    def budget(self, context=None, parallel=None, **extra):
        self.config.write_text(json.dumps({"text_config": self.model}))
        self.policy.write_text(yaml.safe_dump(dict(
            defaults=self.defaults, models={"future": dict(config=str(self.config), **extra)})))
        return plan("future", context, parallel, self.policy)

    def test_dense_shape_and_scaling(self):
        self.assertEqual(self.budget(), (131072, 4, 15 * GIB))
        self.assertEqual(self.budget(65536, 2), (65536, 2, 15 * GIB // 4))
        self.model["num_key_value_heads"] *= 2
        self.assertEqual(self.budget()[2], 30 * GIB)

    def test_hybrid_and_window(self):
        self.model["layer_types"] = ["full_attention", "linear_attention"] * 6
        self.assertEqual(self.budget()[2], 8 * GIB)
        self.model.update(layer_types=["sliding_attention"] * 12, sliding_window=2048)
        self.assertEqual(self.budget()[2], 5 * GIB // 4)

    def test_sample(self):
        self.model["indexer_head_dim"] = 128
        with self.assertRaises(ValueError):
            self.budget()
        sample = dict(gib=41.2, tokens=4065906)
        self.assertEqual(self.budget(sample=sample)[2], 29 * GIB // 4)
        self.assertEqual(self.budget(65536, 2, sample=sample)[2], 2 * GIB)

    def test_limits(self):
        for args in [(0, 4), (65536, -1), (262145, 1), (262144, 8)]:
            with self.assertRaises(ValueError):
                self.budget(*args)
        self.model["max_position_embeddings"] = 32768
        self.assertEqual(self.budget()[0], 32768)

    def test_new_standard_model_without_entry(self):
        folder = self.root / "vllm/new/model"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(self.model))
        self.policy.write_text(yaml.safe_dump(dict(defaults=self.defaults, models={})))
        with patch.dict(os.environ, {"HOME": str(self.root)},
                        clear=False):
            os.environ.pop("LLM_TOP_VLLM_DATA", None)
            self.assertEqual(plan("new", policy=self.policy), (131072, 4, 15 * GIB))

    def test_relative_config_uses_data_root(self):
        data = self.root / "dataset"
        folder = data / "future/model"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"text_config": self.model}))
        self.policy.write_text(yaml.safe_dump(dict(
            defaults=self.defaults,
            models={"future": {"config": "future/model/config.json"}})))
        with patch.dict(os.environ, {"LLM_TOP_VLLM_DATA": str(data)}):
            self.assertEqual(plan("future", policy=self.policy),
                             (131072, 4, 15 * GIB))

    def test_data_root_overrides_home_default(self):
        data = self.root / "dataset"
        folder = data / "new/model"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(self.model))
        self.policy.write_text(yaml.safe_dump(dict(defaults=self.defaults, models={})))
        with patch.dict(os.environ, {
                "HOME": str(self.root), "LLM_TOP_VLLM_DATA": str(data)}):
            self.assertEqual(plan("new", policy=self.policy), (131072, 4, 15 * GIB))

    def test_compressed_fp8_cache(self):
        self.model.update(num_key_value_heads=4, num_hidden_layers=64,
                          layer_types=["linear_attention"] * 48
                          + ["full_attention"] * 16)
        self.config.write_text(json.dumps({
            "text_config": self.model,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "kv_cache_scheme": {"type": "float", "num_bits": 8},
            },
        }))
        self.policy.write_text(yaml.safe_dump(dict(
            defaults=self.defaults,
            models={"future": {"config": str(self.config)}},
        )))
        self.assertEqual(plan("future", policy=self.policy)[2], 20.5 * GIB)
        self.assertEqual(plan("future", 65536, 2, self.policy)[2], 5.25 * GIB)
