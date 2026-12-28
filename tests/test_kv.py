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


class EditorTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        import llm_top_kv as kv
        from llm_top_kv_menu import CacheMenu
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.prefs = root / "settings/kv.json"
        config = root / "model.json"
        config.write_text(json.dumps(dict(num_hidden_layers=12, num_attention_heads=16,
                                          head_dim=256, num_key_value_heads=2)))
        policy = root / "policy.yaml"
        policy.write_text(yaml.safe_dump(dict(
            defaults=dict(context=131072, parallel=4, reserve_percent=25,
                          ceiling_gib=48, config=str(config)), models={})))
        patcher = patch.multiple(kv, POLICY=policy, PREFERENCES=self.prefs)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.menu = CacheMenu(["first", "second"], "second")
        self.press("enter")

    def press(self, *actions):
        for key in actions:
            self.menu.handle(key if len(key) > 1 else None, key)

    def test_edit_save_and_reset(self):
        self.press("left", "down", "left", "left")
        self.assertIn("3.75 GiB", "\n".join(self.menu.lines()))
        self.press("down", "enter")
        self.assertEqual(plan("second")[:2], (65536, 2))
        self.assertEqual(plan("first")[:2], (131072, 4))
        self.press("enter", "r", "enter")
        self.assertEqual(plan("second")[:2], (131072, 4))
        self.assertEqual(json.loads(self.prefs.read_text()), {})

    def test_partial_save_stores_effective_values(self):
        import llm_top_kv as kv
        kv.save_profile("second", parallel=2)
        self.assertEqual(json.loads(self.prefs.read_text())["second"],
                         {"context": 131072, "parallel": 2})
        kv.save_profile("first", context=65536)
        self.assertEqual(json.loads(self.prefs.read_text())["first"],
                         {"context": 65536, "parallel": 4})
        self.assertEqual(plan("first")[:2], (65536, 4))

    def test_reset_ignores_damage_in_another_entry(self):
        import llm_top_kv as kv
        damaged = {
            "first": {"context": None, "parallel": 4},
            "second": {"context": 131072, "parallel": 4},
        }
        self.prefs.parent.mkdir(parents=True)
        self.prefs.write_text(json.dumps(damaged))
        kv.save_profile("second")
        self.assertNotIn("second", json.loads(self.prefs.read_text()))

    def test_menu_reset_ignores_damage_in_another_entry(self):
        damaged = {
            "first": {"context": None, "parallel": 4},
            "second": {"context": 131072, "parallel": 4},
        }
        self.prefs.parent.mkdir(parents=True)
        self.prefs.write_text(json.dumps(damaged))
        self.press("r", "enter")
        self.assertNotIn("second", json.loads(self.prefs.read_text()))
        self.assertIn("first", json.loads(self.prefs.read_text()))

    def test_typed_input_cancel_and_invalid_save(self):
        self.press(*"32768", "enter", "1", "escape")
        self.assertFalse(self.prefs.exists())
        self.press("enter", "enter", "9", "9", "enter", "enter")
        self.assertIn("ceiling", self.menu.message)
        self.assertFalse(self.prefs.exists())
        self.press("up", "2", "enter", "enter")
        self.assertEqual(plan("second")[:2], (131072, 2))

    def test_compressed_fp8_cache_and_model_memory(self):
        import llm_top_kv as kv
        cfg = kv.POLICY.parent / "model.json"
        model = json.loads(cfg.read_text())
        model.update(num_key_value_heads=4, num_hidden_layers=64,
                     layer_types=["linear_attention"] * 48 + ["full_attention"] * 16)
        raw = dict(text_config=model, quantization_config={
            "quant_method": "compressed-tensors",
            "kv_cache_scheme": {"type": "float", "num_bits": 8}})
        cfg.write_text(json.dumps(raw))
        self.assertEqual(kv.model_memory("first"), (131072, 4, None, 20.5))
        with (cfg.parent / "weights.safetensors").open("wb") as stream:
            stream.truncate(GIB)
        self.assertEqual(kv.model_memory("first"), (131072, 4, 21.5, 20.5))
        self.assertEqual(plan("first", 65536, 2)[2], 5.25 * GIB)
        raw["quantization_config"].pop("kv_cache_scheme")
        cfg.write_text(json.dumps(raw))
        self.assertEqual(plan("first")[2], 40.5 * GIB)
