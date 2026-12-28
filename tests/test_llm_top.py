import copy
import datetime as dt
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from collections import deque
from unittest import mock


ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import llm_top_common as common
import llm_top_ollama as ollama
import llm_top_usage as usage_pricing
import llm_top_vllm as vllm


SPEC = importlib.util.spec_from_file_location("llm_top_main", ROOT / "llm-top.py")
main = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(main)


def metric(name, value, model="m", engine="0", extra=""):
    labels = f'model_name="{model}",engine="{engine}"'
    if extra:
        labels += "," + extra
    return f"{name}{{{labels}}} {value}\n"


class CommonTests(unittest.TestCase):
    @mock.patch.object(common, "_lan_ipv4", return_value="192.168.1.7")
    @mock.patch.object(common, "_listening")
    def test_openai_addresses(self, listening, lan):
        listening.return_value = True
        line = common.api_line("Ollama", 11434)
        self.assertIn("Ollama active", line)
        self.assertIn("LAN http://192.168.1.7:11434/v1", line)
        listening.side_effect = [False, True, False, False]
        line = common.api_line("vLLM", 8000)
        self.assertIn("local http://127.0.0.1:8000/v1", line)
        self.assertIn("LAN IP 192.168.1.7", line)
        self.assertIn("offline", common.api_line("Ollama", 11434))

    def test_swap_waiting_and_remote_url(self):
        monitor = mock.Mock(url="http://127.0.0.1:8000", error=None,
                            swap_status="llama-swap · loading")
        self.assertNotIn("active", vllm.api_line(monitor))
        monitor.swap_status = ""
        monitor.url = "http://remote:9000"
        self.assertIn("http://remote:9000/v1", vllm.api_line(monitor))

    def test_model_names_and_prices_are_shared(self):
        self.assertEqual(common.short("hf.co/Org/Name-GGUF:Q4_K_M"), "Name")
        self.assertEqual(common.price_of("mistral-small-4-oc"), (0.1275, 0.51))
        self.assertEqual(common.price_of("nemochonk-nano"), (0.0758625, 0.21675))
        self.assertAlmostEqual(common.cached_price_of("nemochonk-nano"), 0.00903125)
        registry = "registry.ollama.ai/library/nemochonk-nano:latest"
        self.assertEqual(common.base_name(registry), "nemochonk-nano:latest")
        self.assertEqual(common.price_of(registry), (0.0758625, 0.21675))
        self.assertAlmostEqual(common.cached_price_of(registry), 0.00903125)
        self.assertEqual(
            common.price_of("registry.ollama.ai/namespace/mistral-small-4-oc:latest"),
            (0.1275, 0.51),
        )
        self.assertIsNone(common.price_of("unknown-model"))
        self.assertEqual(common.eur(0.5), "0.5000€")
        self.assertEqual(common.eur(1.25), "1.25€")

    def test_vllm_prices_include_cached_tokens(self):
        for name, base, cached_usd in (
            ("qwen4-35b-a3b", "qwen4:35b-a3b", 0.06),
            ("qwen4-satellitedown", "qwen4:35b-a3b", 0.06),
            ("gb10/Qwen4-Satellitedown:latest", "qwen4:35b-a3b", 0.06),
            ("gb10/qwen3.8-nvfp4", "qwen3.8:27b", 0.10),
            ("qwen3-coder-next", "qwen3-coder-next", 0.12),
        ):
            with self.subTest(name=name):
                prices = common.price_of(name)
                cached = common.cached_price_of(name)
                self.assertEqual(prices, common.price_of(base))
                self.assertEqual(cached, common.cached_price_of(base))
                self.assertAlmostEqual(cached, cached_usd * common.USD_TO_EUR)
                self.assertAlmostEqual(
                    common.token_cost(2_000_000, 1_000_000, prices, cached, 1_000_000),
                    sum(prices) + cached,
                )
        self.assertIsNone(common.price_of("qwen4-other"))
        self.assertIsNone(common.cached_price_of("qwen4-other"))

    def test_graph_defaults_to_56_by_6(self):
        settings = common.DisplaySettings()
        self.assertEqual(
            (settings.graph_width, settings.graph_height), (56, 6)
        )

    def test_bienenelfe_uses_rounded_list_prices(self):
        self.assertEqual(common._USD_PRICES["bienenelfe-1.1"], (0.41, 0.77))
        prices = common.price_of("bienenelfe-1.1")
        self.assertAlmostEqual(prices[0], 0.3485)
        self.assertAlmostEqual(prices[1], 0.6545)

    def test_plain_frame_removes_terminal_formatting(self):
        output = io.StringIO()
        with mock.patch.object(common.sys, "stdout", new=output):
            common.write_frame(
                [f"{common.RED}Error{common.RST}", "ok"], plain=True
            )
        self.assertEqual(output.getvalue(), "Error\nok\n")

    def test_token_cost_separates_cached_input(self):
        prices = (0.0758625, 0.21675)
        # 1M normal input, 1M cached input, and 1M output.
        self.assertAlmostEqual(
            common.token_cost(2000000, 1000000, prices, 0.00903125, 1000000),
            0.0758625 + 0.00903125 + 0.21675,
        )
        self.assertIsNone(common.token_cost(2000000, 1000000, prices, None, 1))
        self.assertIsNone(common.token_cost(2000000, 1000000, None, 0.00903125, 0))

    def test_cost_summary_combines_backends_and_iso_week(self):
        # Wednesday, 2026-12-23: Monday through Sunday is the ISO week.
        now = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        ollama_history = {
            "total": {"eur": 0.121, "out": 1000},
            "days": {
                "2026-12-20": {"eur": 0.100, "out": 100},  # previous week
                "2026-12-21": {"eur": 0.010, "out": 20},
                "2026-12-23": {"eur": 0.001, "out": 1},
                "2026-12-28": {"eur": 0.010, "out": 10},  # next week
            },
        }
        vllm_history = {
            "total": {"eur": 0.242, "out": 2000},
            "days": {
                "2026-12-20": {"eur": 0.200, "out": 200},
                "2026-12-21": {"eur": 0.020, "out": 20},
                "2026-12-23": {"eur": 0.002, "out": 2},
                "2026-12-28": {"eur": 0.020, "out": 20},
            },
            "coverage": {"snapshots": 2},
        }
        lines = common.cost_summary(ollama_history, vllm_history, now=now)
        self.assertEqual(lines, [
            "today 0.0030€ · week 0.0330€ · total ≥0.3630€",
            "today 3       · week 43      · total ≥3k",
        ])
        self.assertNotIn("O ", lines[0])
        self.assertNotIn("gap", lines[0])

    def test_cost_summary_marks_gaps_and_missing_backends(self):
        now = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        date = "2026-12-23"
        ollama_history = {"days": {date: {"eur": 0.001}}}
        vllm_history = {
            "days": {date: {"eur": 0.002}},
            "day_gaps": {date: 1},
            "coverage": {"snapshots": 2},
        }
        lines = common.cost_summary(ollama_history, vllm_history, now=now)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("today ≥0.0030€"))
        self.assertNotIn("gap", lines[0])

        missing_vllm = common.cost_summary(
            ollama_history, vllm._new_history(), now=now
        )
        self.assertEqual(len(missing_vllm), 2)
        self.assertTrue(missing_vllm[0].startswith("today ≥0.0010€"))
        self.assertNotIn("O ", missing_vllm[0])

    def test_cost_summary_marks_unassigned_vllm_gaps(self):
        now = time.mktime((2026, 12, 23, 12, 0, 0, 0, 0, -1))
        date = "2026-12-23"
        ollama_history = {
            "total": {"eur": 0.001},
            "days": {date: {"eur": 0.001}},
        }
        vllm_history = {
            "total": {"eur": 0.002},
            "days": {date: {"eur": 0.002}},
            # Older state: a global gap, but no day-level assignment.
            "coverage": {"snapshots": 2, "baselines": 1},
        }
        lines = common.cost_summary(ollama_history, vllm_history, now=now)
        self.assertEqual(lines, [
            "today ≥0.0030€ · week ≥0.0030€ · total ≥0.0030€",
            "today ≥0       · week ≥0       · total ≥0",
        ])
        self.assertNotIn("gap", lines[0])

    def test_system_header_uses_common_system_values(self):
        with mock.patch.object(common, "ram", return_value=(50.0, 100.0)), \
                mock.patch.object(common, "net", return_value=None), \
                mock.patch.object(common, "gpu", return_value=None), \
                mock.patch.object(common, "ollama_service_status", return_value=None):
            lines = common.system_header("test", model_gb=12)
        self.assertIn("test", lines[0])
        self.assertIn("50.0/100 GB", lines[1])
        self.assertIn("Models 12 GB", lines[1])

    def test_system_header_displays_active_before_paused_status(self):
        with mock.patch.object(common, "ram", return_value=(50.0, 100.0)), \
                mock.patch.object(common, "net", return_value=None), \
                mock.patch.object(common, "gpu", return_value=None), \
                mock.patch.object(
                    common, "ollama_service_status",
                    return_value="Ollama paused · vLLM container active",
                ):
            lines = common.system_header("test")
        self.assertEqual(
            lines[-1],
            f"{common.LIGHT_GRN}vLLM container active{common.RST} · "
            f"{common.LIGHT_RED}Ollama paused{common.RST}",
        )


class TemperatureGraphTests(unittest.TestCase):
    def test_graph_covers_only_the_last_thirty_minutes(self):
        graph, low, high = common.temperature_graph(
            [(-1, 100), (0, 60), (900, 70), (1800, 80), (1801, 90)],
            now=1800,
            width=3,
        )
        self.assertEqual(graph, "▁▄█")
        self.assertEqual((low, high), (60, 80))

    def test_constant_temperature_remains_visible(self):
        graph, low, high = common.temperature_graph(
            [(1799, 63)], now=1800, width=3
        )
        self.assertEqual(graph, "▄▄▄")
        self.assertEqual((low, high), (63, 63))
        self.assertEqual(
            common.temperature_graph([], now=1800), ("", None, None)
        )
        rows, low, high = common.temperature_graph_rows(
            [(1799, 63)], now=1800, width=3
        )
        self.assertEqual(len(rows), common.TEMPERATURE_HEIGHT)
        self.assertTrue(any(row.strip() for row in rows))
        self.assertEqual((low, high), (63, 63))
        self.assertEqual(
            common.temperature_graph_rows([], now=1800), ([], None, None)
        )

    def test_sparse_samples_fill_the_graph(self):
        graph, low, high = common.temperature_graph(
            [(100, 60), (101, 62)], now=102, width=5
        )
        self.assertEqual(len(graph), 5)
        self.assertNotIn(" ", graph)
        self.assertEqual((low, high), (60, 62))

    def test_graph_rows_are_taller_than_the_sparkline(self):
        rows, low, high = common.temperature_graph_rows(
            [(0, 60), (900, 70), (1800, 80)], now=1800, width=5, height=6
        )
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(len(row) <= 5 for row in rows))
        self.assertIn("·", "".join(rows))
        self.assertFalse(any("\u2800" < char <= "\u28ff" for char in "".join(rows)))
        self.assertEqual((low, high), (60, 80))

    def test_gpu_stores_only_new_measurements(self):
        state = {"time": 0.0, "value": None, "temperatures": deque()}
        results = [
            mock.Mock(stdout="60, 50, 100.00, 1000\n"),
            mock.Mock(stdout="62, 60, 110.00, 1100\n"),
        ]
        with mock.patch.dict(common._gpu, state, clear=True), \
                mock.patch.object(common.time, "time", side_effect=[100, 101, 103]), \
                mock.patch.object(common.subprocess, "run", side_effect=results) as run:
            self.assertEqual(common.gpu()[0], 60)
            self.assertEqual(common.gpu()[0], 60)
            self.assertEqual(common.gpu()[0], 62)
            self.assertEqual(
                list(common._gpu["temperatures"]), [(100, 60), (103, 62)]
            )
        self.assertEqual(run.call_count, 2)

    def test_system_header_shows_temperature_graph(self):
        history = deque([(0, 60), (900, 70), (1800, 80)])
        with mock.patch.dict(common._gpu, {"temperatures": history}), \
                mock.patch.object(common, "ram", return_value=(50.0, 100.0)), \
                mock.patch.object(common, "net", return_value=None), \
                mock.patch.object(
                    common, "gpu", return_value=[80, 50, 100, 1000]
                ), \
                mock.patch.object(
                    common, "ollama_service_status", return_value=None
                ), \
                mock.patch.object(common.time, "time", return_value=1800):
            lines = common.system_header("test")
        self.assertIn("GPU", lines[3])
        self.assertIn("30 min", lines[3])
        self.assertIn("Min/Max", lines[3])
        self.assertIn("60–80 °C", lines[3])
        self.assertEqual(
            len(lines[4:]), common.display.graph_height + 2
        )
        self.assertIn("┌", lines[4])
        self.assertIn("└", lines[-1])
        self.assertIn(common.TEMPERATURE_BACKGROUND, lines[4])
        graph_text = "\n".join(lines[5:-1])
        self.assertIn("·", graph_text)
        self.assertFalse(
            any("\u2800" < char <= "\u28ff" for char in graph_text)
        )
        self.assertIn(common.LIGHT_GRN, graph_text)


class ServiceStatusTests(unittest.TestCase):
    def setUp(self):
        common._service_status.update(time=0.0, value=None)

    def tearDown(self):
        common._service_status.update(time=0.0, value=None)

    def test_active_model_switch_lock_has_priority(self):
        with mock.patch.object(common, "_wechsel_lock_active", return_value=True), \
                mock.patch.object(common.subprocess, "run") as run:
            status = common.ollama_service_status()
        self.assertEqual(status, "Ollama lock active · model switch in progress")
        run.assert_not_called()

    def test_inactive_ollama_and_vllm_container_shows_pause(self):
        with mock.patch.object(common, "_wechsel_lock_active", return_value=False), \
                mock.patch.object(common.subprocess, "run") as run:
            run.side_effect = [
                mock.Mock(returncode=3),
                mock.Mock(stdout="nemochonk\n"),
            ]
            status = common.ollama_service_status()
        self.assertEqual(status, "Ollama paused · vLLM container active")


class VllmMetricTests(unittest.TestCase):
    def test_labels_scientific_notation_and_comments(self):
        text = (
            "# HELP vllm:generation_tokens_total test\n"
            + metric("vllm:generation_tokens_total", "1.280626e+06")
            + 'vllm:num_requests_running{model_name="m",engine="0",note="a\\\"b"} 2\n'
            + "not a sample\n"
        )
        samples = vllm.parse_metrics(text)
        self.assertEqual(
            vllm.metric_sum(samples, "vllm:generation_tokens_total", ("m", "0")),
            1280626.0,
        )
        self.assertEqual(vllm.metric_groups(samples), [("m", "0")])
        self.assertEqual(len(samples), 2)

    def test_additional_labels_are_summed(self):
        samples = vllm.parse_metrics(
            metric("vllm:request_success_total", 2, extra='finished_reason="stop"')
            + metric("vllm:request_success_total", 3, extra='finished_reason="length"')
        )
        self.assertEqual(
            vllm.metric_sum(samples, "vllm:request_success_total", ("m", "0")), 5
        )

    def test_completed_stats_use_histogram_sums(self):
        samples = vllm.parse_metrics(
            metric("vllm:request_success_total", 2)
            + metric("vllm:request_prompt_tokens_sum", 300)
            + metric("vllm:request_generation_tokens_sum", 200)
            + metric("vllm:request_prefill_kv_computed_tokens_sum", 1000)
            + metric("vllm:request_prefill_time_seconds_sum", 2)
            + metric("vllm:request_time_per_output_token_seconds_count", 2)
            + metric("vllm:request_time_per_output_token_seconds_sum", 0.5)
            + metric("vllm:spec_decode_num_accepted_tokens_total", 30)
            + metric("vllm:spec_decode_num_draft_tokens_total", 100)
        )
        stats = vllm.completed_stats(samples, ("m", "0"))
        self.assertEqual(stats["prompt_avg"], 150)
        self.assertEqual(stats["generation_avg"], 100)
        self.assertEqual(stats["prefill_rate"], 500)
        self.assertEqual(stats["output_rate"], 4)
        self.assertEqual(stats["spec"], 0.3)

    def test_rate_uses_snapshot_near_three_seconds(self):
        tracker = vllm.RateTracker()
        for now, value in ((0, 100), (1, 130), (4, 190)):
            tracker.add(vllm.parse_metrics(
                metric("vllm:generation_tokens_total", value)), now)
        self.assertAlmostEqual(tracker.rate("vllm:generation_tokens_total", ("m", "0")), 20)

    def test_output_windows_interpolate_and_include_idle_time(self):
        tracker = vllm.RateTracker()
        name, group = "vllm:generation_tokens_total", ("m", "0")
        def add(stamp, counter):
            tracker.add(vllm.parse_metrics(metric(name, counter)), stamp)
        add(0, 100)
        add(59, 690)
        self.assertIsNone(tracker.rate(name, group, 60))
        add(60, 700)
        self.assertEqual(tracker.rate(name, group, 60), 10)
        add(239, 700)
        self.assertEqual(tracker.rate(name, group, 60), 0)
        add(241, 740)
        self.assertIsNone(tracker.rate(name, group, 300))
        add(297, 1740)
        add(300, 1800)
        self.assertEqual(tracker.rate(name, group), 20)
        self.assertEqual(tracker.rate(name, group, 60), 18)
        self.assertAlmostEqual(tracker.rate(name, group, 300), 1700 / 300)
        add(301, 1810)
        self.assertAlmostEqual(tracker.rate(name, group, 300), 1700 / 300)
        add(601, 1810)
        self.assertEqual(tracker.rate(name, group, 300), 0)
        self.assertEqual(len(tracker.history[name, group]), 2)

    def test_windows_reset_on_restart_missing_model_and_counter_drop(self):
        tracker = vllm.RateTracker()
        name, group = "vllm:generation_tokens_total", ("m", "0")
        def add(stamp, count, model="m", start=1):
            tracker.add(vllm.parse_metrics(metric(name, count, model)
                        + f"process_start_time_seconds {start}\n"), stamp)
        add(0, 1)
        add(60, 61)
        add(61, 2)
        add(62, 200)
        self.assertIsNone(tracker.rate(name, group, 60))
        add(121, 300)
        add(122, 400, start=2)
        self.assertIsNone(tracker.rate(name, group, 60))
        add(123, 50, model="other", start=2)
        add(184, 500, start=2)
        self.assertIsNone(tracker.rate(name, group, 60))

    def test_counter_reset_does_not_create_negative_rate(self):
        tracker = vllm.RateTracker()
        tracker.add(vllm.parse_metrics(metric("vllm:generation_tokens_total", 100)), 0)
        tracker.add(vllm.parse_metrics(metric("vllm:generation_tokens_total", 10)), 1)
        self.assertIsNone(tracker.rate("vllm:generation_tokens_total", ("m", "0")))

    def test_missing_metric_is_not_zero(self):
        tracker = vllm.RateTracker()
        tracker.add({}, 0)
        tracker.add(vllm.parse_metrics(metric("vllm:generation_tokens_total", 10)), 1)
        self.assertIsNone(tracker.rate("vllm:prompt_tokens_total", ("m", "0")))


class UsagePricingTests(unittest.TestCase):
    def test_current_overrides_and_cache_defaults(self):
        nemo = usage_pricing.rates_for_model("nemochonk-nano")
        self.assertEqual(nemo["source"], "current override")
        self.assertAlmostEqual(nemo["input"] * 1000000, 0.08925)
        self.assertAlmostEqual(nemo["cacheRead"] * 1000000, 0.010625)
        self.assertAlmostEqual(nemo["output"] * 1000000, 0.255)

        qwen = usage_pricing.rates_for_model("qwen4-35b-a3b")
        self.assertEqual(qwen["source"], "current override")
        for key in ("cacheRead", "cacheWrite", "cacheWrite1h"):
            self.assertEqual(qwen[key], qwen["input"])
        self.assertAlmostEqual(qwen["output"] * 1000000, 0.36)

    def test_aliases_resolve_latest_without_hiding_cycles(self):
        expected = "qwen3-coder-next:latest"
        self.assertEqual(usage_pricing.resolve_model("qwen3-coder-next"), expected)
        self.assertEqual(usage_pricing.resolve_model(expected), expected)
        self.assertEqual(
            usage_pricing.resolve_model("gb10/qwen3-coder-next"), expected
        )
        self.assertEqual(
            usage_pricing.resolve_model("gb10/qwen4-satellitedown:latest"),
            "qwen4:35b-a3b",
        )
        self.assertIsNone(usage_pricing.resolve_model("a", {"a": "b", "b": "a"}))
        self.assertIsNone(usage_pricing.resolve_model("a", {"a": "a"}))
        self.assertAlmostEqual(
            usage_pricing.rates_for_model("qwen3-coder-next")["input"],
            0.12 / 1000000,
        )

    def test_category_costs_and_reasoning_subset(self):
        totals = {
            "uncachedInputTokens": 1000000,
            "cachedInputTokens": 2000000,
            "cacheCreationTokens": 3000000,
            "outputTokens": 4000000,
            "reasoningTokens": 1000000,
        }
        rates = {
            "input": 0.000001,
            "cacheRead": 0.0000001,
            "cacheWrite": 0.0000002,
            "cacheWrite1h": 0.0000003,
            "output": 0.000002,
        }
        category = usage_pricing.cost_by_category(
            totals, rates, cache_creation_1h=1000000
        )
        self.assertAlmostEqual(category["input"], 1.0)
        self.assertAlmostEqual(category["cacheRead"], 0.2)
        self.assertAlmostEqual(category["cacheWrite"], 0.7)
        self.assertAlmostEqual(category["output"], 8.0)
        # Reasoning is already included in outputTokens, never another category.
        without_reasoning = dict(totals, reasoningTokens=0)
        self.assertEqual(
            category,
            usage_pricing.cost_by_category(
                without_reasoning, rates, cache_creation_1h=1000000
            ),
        )
        # The one-hour count is clamped to the available creation count.
        clamped = usage_pricing.cost_by_category(
            totals, rates, cache_creation_1h=9000000
        )
        self.assertAlmostEqual(clamped["cacheWrite"], 0.9)
        self.assertIsNone(usage_pricing.normalize_totals(
            dict(totals, reasoningTokens=5000000)
        ))

    def test_prompt_generation_conversion_and_category_sum(self):
        result = usage_pricing.price_prompt_generation(
            "nemochonk-nano", 2000000, 500000, 200000
        )
        expected_usd = (
            1800000 * 0.08925 + 200000 * 0.010625 + 500000 * 0.255
        ) / 1000000
        self.assertEqual(result["costSource"], "modelPriced")
        self.assertAlmostEqual(result["costUsd"], expected_usd)
        self.assertAlmostEqual(result["costEur"], expected_usd * 0.85)
        self.assertAlmostEqual(sum(result["categoryCostUsd"].values()), expected_usd)
        for key, value in result["categoryCostUsd"].items():
            self.assertAlmostEqual(
                result["categoryCostEur"][key], value * 0.85
            )

    def test_legacy_reference_is_a_complete_fallback(self):
        rates = usage_pricing.rates_for_model("mistral-small-4-oc")
        self.assertEqual(rates["source"], "legacy reference")
        self.assertAlmostEqual(rates["input"] * 1000000, 0.15)
        self.assertAlmostEqual(rates["output"] * 1000000, 0.60)
        result = usage_pricing.price_prompt_generation(
            "mistral-small-4-oc", 1000000, 1000000
        )
        # The old EUR reference gives 0.1275 + 0.51 EUR per million tokens.
        self.assertAlmostEqual(result["costEur"], 0.6375)

    def test_unpriced_and_provider_reported_records(self):
        record = {
            "model": "not-priced",
            "totals": {
                "uncachedInputTokens": 10,
                "cachedInputTokens": 20,
                "cacheCreationTokens": 30,
                "outputTokens": 40,
                "reasoningTokens": 5,
            },
        }
        result = usage_pricing.price_record(record)
        self.assertEqual(result["costSource"], "unpriced")
        self.assertEqual(result["costUsd"], 0)
        self.assertEqual(result["costEur"], 0)
        self.assertEqual(result["unpricedTokens"], 100)

        reported = usage_pricing.price_record(
            dict(record, reportedCostUsd=12.5)
        )
        self.assertEqual(reported["costSource"], "providerReported")
        self.assertEqual(reported["costUsd"], 12.5)
        self.assertAlmostEqual(reported["costEur"], 10.625)
        self.assertIsNone(reported["categoryCostUsd"])

    def test_model_filters_and_canonicalization(self):
        record = {"model": "qwen4-35b-a3b", "provider": "ollama"}
        selector = {"model": "qwen4-35b-a3b", "provider": "ollama"}
        self.assertTrue(usage_pricing.keeps_usage_record(
            {"include": [selector]}, record
        ))
        self.assertFalse(usage_pricing.keeps_usage_record(
            {"include": [dict(selector, provider="other")]}, record
        ))
        self.assertFalse(usage_pricing.keeps_usage_record(
            {"exclude": [selector]}, record
        ))
        self.assertFalse(usage_pricing.keeps_usage_record(
            {"include": []}, record
        ))
        self.assertEqual(
            usage_pricing.canonical_model_filter(
                {"include": [selector, selector], "exclude": []}
            ),
            {"include": [selector]},
        )

    def test_cet_days_and_half_open_exact_windows(self):
        def timestamp_ms(day, hour, minute=0):
            return dt.datetime(
                2026, 12, day, hour, minute, tzinfo=dt.timezone.utc
            ).timestamp() * 1000

        before_cet_day = timestamp_ms(21, 22, 30)  # 23:30 CET on Dec 21
        in_cet_day = timestamp_ms(21, 23, 30)      # 00:30 CET on Dec 22
        after_cet_day = timestamp_ms(22, 23, 30)   # 00:30 CET on Dec 23
        self.assertEqual(
            usage_pricing.day_for_timestamp(in_cet_day), "2026-12-22"
        )
        in_day = usage_pricing.usage_timestamp_filter(
            since_day="2026-12-22", until_day="2026-12-22"
        )
        self.assertFalse(in_day(before_cet_day))
        self.assertTrue(in_day(in_cet_day))
        self.assertFalse(in_day(after_cet_day))

        exact = usage_pricing.usage_timestamp_filter(
            since_time_ms=1000, until_time_ms=2000
        )
        self.assertFalse(exact(999))
        self.assertTrue(exact(1000))
        self.assertTrue(exact(1999))
        self.assertFalse(exact(2000))
        self.assertFalse(exact(True))


class OllamaTests(unittest.TestCase):
    def test_log_patterns_extract_slot_values(self):
        match = ollama.RE_GEN.search(
            "n_gen = 42, tg = 12.3 t/s, tg_3s = 10.0"
        )
        self.assertIsNotNone(match)
        self.assertEqual(match.groups(), ("42", "12.3", "10.0"))
        match = ollama.RE_PP.search(
            "prompt processing, n_tokens = 100, progress = 0.5 50/100 tokens per second"
        )
        self.assertIsNotNone(match)
        self.assertEqual(match.group(1), "100")

    def test_generation_log_line_updates_slot(self):
        ollama.slots.clear()
        ollama.pending.clear()
        ollama.done.clear()
        ollama.assigned.clear()
        ollama.guess_model.clear()
        old_start = ollama.START
        ollama.START = 0
        self.addCleanup(setattr, ollama, "START", old_start)
        line = (
            "1700000000.000 host ollama: slot print_timing: id  0 | task 1 | "
            "n_gen = 10, tg = 5.0 t/s, tg_3s = 4.0"
        )
        with mock.patch.object(ollama, "model_of", return_value="m"):
            ollama.handle(line)
        self.assertEqual(ollama.slots[("m", 0)]["state"], "gen")
        self.assertEqual(ollama.slots[("m", 0)]["n_gen"], 10)


class OllamaStatisticsTests(unittest.TestCase):
    def setUp(self):
        ollama._reset_history_parser()
        ollama.runners = []
        ollama.log_runners = []
        self.addCleanup(ollama._reset_history_parser)

    @staticmethod
    def journal_line(ts, text, task=1, slot_id=0):
        return (
            f"{ts:.6f} host ollama: slot print_timing: id  {slot_id} | "
            f"task {task} | {text}"
        )

    def test_request_usage_distinguishes_incomplete_unknown_and_unpriced(self):
        complete = {
            "model": "mistral-small-4-oc", "prompt": 1000000,
            "gen": (500000, 10.0, 20.0),
        }
        usage, cost = ollama.request_usage(complete)
        self.assertEqual(usage["n"], 1)
        self.assertEqual(usage["in"], 1000000)
        self.assertEqual(usage["out"], 500000)
        self.assertEqual(usage["incomplete"], 0)
        self.assertEqual(usage["unpriced"], 0)
        self.assertAlmostEqual(cost, 0.1275 + 0.51 * 0.5)

        prefill_only = {
            "model": "mistral-small-4-oc", "prompt": 1000,
            "pp": (1000, 100.0),
        }
        usage, cost = ollama.request_usage(prefill_only)
        self.assertEqual(usage["in"], 1000)
        self.assertEqual(usage["out"], 0)
        self.assertEqual(usage["incomplete"], 1)
        self.assertEqual(usage["unpriced"], 1)
        self.assertIsNone(cost)

        unknown = {
            "model": "?", "prompt": 100, "gen": (20, 2.0, 10.0),
        }
        usage, cost = ollama.request_usage(unknown)
        self.assertEqual(usage["unknown"], 1)
        self.assertEqual(usage["unpriced"], 1)
        self.assertIsNone(cost)

        unpriced = {
            "model": "not-in-the-price-table", "prompt": 100,
            "gen": (20, 2.0, 10.0),
        }
        usage, cost = ollama.request_usage(unpriced)
        self.assertEqual(usage["unknown"], 0)
        self.assertEqual(usage["unpriced"], 1)
        self.assertIsNone(cost)

    def test_complete_nemo_request_uses_current_override(self):
        usage, cost = ollama.request_usage({
            "model": "nemochonk-nano:latest",
            "prompt": 1000000,
            "gen": (500000, 10.0, 20.0),
        })
        self.assertEqual(set(usage), set(common.USAGE_KEYS))
        self.assertEqual(usage["incomplete"], 0)
        self.assertEqual(usage["unpriced"], 0)
        # USD/M 0.08925 input and 0.255 output, converted to EUR.
        self.assertAlmostEqual(cost, 0.1842375)
        self.assertAlmostEqual(usage["eur"], cost)

    def test_complete_and_duplicate_journal_requests_are_counted_once(self):
        ts = time.time() - 10
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000000"
            ),
            self.journal_line(
                ts + 1,
                "prompt eval time = 10.0 ms / 1000000 tokens, "
                "100000.0 tokens per second",
            ),
            self.journal_line(
                ts + 2,
                "eval time = 20.0 ms / 500000 tokens, "
                "25000.0 tokens per second",
            ),
            self.journal_line(ts + 3, "stop processing: n_tokens = 500000"),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines:
                ollama.handle(line)
            # A cursor overlap can return the same request again.
            for line in lines:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000000)
        self.assertEqual(ollama.history["total"]["out"], 500000)
        self.assertAlmostEqual(ollama.history["total"]["eur"], 0.3825)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(len(ollama.done), 1)
        self.assertEqual(ollama.pending, {})

    def test_identical_messages_in_a_new_lifecycle_are_counted(self):
        ts = time.time() - 100
        # The same messages and token values in a later request must not be
        # suppressed by old exact-line entries.
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=1000, output=100)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first + second:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 2000)
        self.assertEqual(ollama.history["total"]["out"], 200)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(len(ollama.done), 2)
        self.assertEqual(ollama.pending, {})

    def test_exact_replay_after_stop_is_not_a_new_lifecycle(self):
        ts = time.time() - 100
        # Even if all journal timestamps are identical, an exact replay of the
        # same line sequence is a cursor overlap.
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
            ),
            self.journal_line(
                ts, "prompt eval time = 10.0 ms / 1000 tokens, "
                "100.0 tokens per second"
            ),
            self.journal_line(
                ts, "eval time = 20.0 ms / 100 tokens, 25.0 tokens per second"
            ),
            self.journal_line(ts, "stop processing: n_tokens = 100"),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines + lines:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000)
        self.assertEqual(ollama.history["total"]["out"], 100)
        self.assertEqual(len(ollama.done), 1)
        self.assertEqual(ollama.pending, {})

    @staticmethod
    def request_lines(ts, prompt=1000, output=100, task=1):
        return [
            OllamaStatisticsTests.journal_line(
                ts, f"new prompt, n_ctx_slot = 128, task.n_tokens = {prompt}", task
            ),
            OllamaStatisticsTests.journal_line(
                ts + 1,
                f"prompt eval time = 10.0 ms / {prompt} tokens, "
                "100.0 tokens per second",
                task,
            ),
            OllamaStatisticsTests.journal_line(
                ts + 2,
                f"eval time = 20.0 ms / {output} tokens, "
                "25.0 tokens per second",
                task,
            ),
            OllamaStatisticsTests.journal_line(
                ts + 3, f"stop processing: n_tokens = {output}", task
            ),
        ]

    def test_overlap_preserves_pending_request_and_counts_each_once(self):
        ts = time.time() - 100
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=2000, output=200)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first:
                ollama.handle(line)
            for line in second[:2]:
                ollama.handle(line)
            # Baseline and follow can return the same old section again.
            for line in first:
                ollama.handle(line)
            self.assertEqual(ollama.history["total"]["n"], 1)
            self.assertIn((0, 1), ollama.pending)
            self.assertEqual(ollama.pending[(0, 1)]["prompt"], 2000)
            for line in second[2:]:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 3000)
        self.assertEqual(ollama.history["total"]["out"], 300)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(ollama.pending, {})

    def test_live_queue_keeps_boundary_and_counts_new_requests_once(self):
        ts = time.time() - 100
        backend = ollama.OllamaBackend()
        backend.ready.set()
        backend.last_history_save = time.time()
        backend.last_model = time.time()
        old = self.request_lines(ts, prompt=1000, output=100)
        new = self.request_lines(ts + 10, prompt=2000, output=200, task=2)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ), mock.patch.object(ollama, "poll_slots"), \
                mock.patch.object(ollama, "_last_poll", time.time()), \
                mock.patch.object(common, "save_state"):
            # The start was context before the saved boundary. A later stop
            # must not turn that old request into a newly counted one.
            backend.lines.put((old[0], False))
            backend.lines.put((old[3], True))
            backend.poll()
            self.assertEqual(ollama.history["total"]["n"], 0)
            self.assertEqual(len(ollama.done), 0)
            self.assertEqual(ollama.pending, {})

            for line in new:
                backend.lines.put((line, True))
            backend.poll()
            self.assertEqual(ollama.history["total"]["n"], 1)
            self.assertEqual(ollama.history["total"]["in"], 2000)
            self.assertEqual(ollama.history["total"]["out"], 200)
            self.assertEqual(len(ollama.done), 1)

            # Cursor overlap and repeated follow lines are idempotent.
            for line in new:
                backend.lines.put((line, True))
            backend.poll()
            self.assertEqual(ollama.history["total"]["n"], 1)
            self.assertEqual(len(ollama.done), 1)

    def test_live_queue_accounts_an_observed_pending_request_once(self):
        ts = time.time() - 100
        backend = ollama.OllamaBackend()
        backend.ready.set()
        backend.last_history_save = time.time()
        backend.last_model = time.time()
        key = (0, 1)
        old_start = self.journal_line(
            ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
        )
        new_start = self.journal_line(
            ts + 10, "new prompt, n_ctx_slot = 128, task.n_tokens = 2000"
        )
        new_eval = self.journal_line(
            ts + 11,
            "prompt eval time = 10.0 ms / 2000 tokens, "
            "100.0 tokens per second",
        )
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ), mock.patch.object(ollama, "poll_slots"), \
                mock.patch.object(ollama, "_last_poll", time.time()), \
                mock.patch.object(common, "save_state"):
            backend.lines.put((old_start, False))
            # Reusing the slot/task starts a new lifecycle. The old pending
            # request is context only; the new one has an observed start.
            backend.lines.put((new_start, True))
            backend.lines.put((new_eval, True))
            backend.poll()
            self.assertEqual(ollama.history["total"]["n"], 0)
            self.assertTrue(ollama.pending[key]["start_after_position"])

            ollama._finish_pending(key, ts + 12, account=True, incremental=True)
            ollama._finish_pending(key, ts + 12, account=True, incremental=True)
            self.assertEqual(ollama.history["total"]["n"], 1)
            self.assertEqual(ollama.history["total"]["in"], 2000)
            self.assertEqual(ollama.history["total"]["incomplete"], 1)
            self.assertEqual(ollama.pending, {})

    def test_live_close_drains_and_saves_before_releasing_lock(self):
        backend = ollama.OllamaBackend()
        lock = mock.Mock()
        lock.acquired = True
        events = []

        def release():
            events.append("release")
            lock.acquired = False

        lock.release.side_effect = release
        backend.history_lock = lock
        for line in self.request_lines(time.time() - 100):
            backend.lines.put((line, True))
        original_drain = backend._drain_items

        def stop_readers():
            events.append("stop")

        def drain_items():
            events.append("drain")
            original_drain()

        def save_state(name, value):
            self.assertEqual(name, "ollama-history")
            events.append(("save", value["total"]["n"], lock.acquired))

        backend._stop_readers = stop_readers
        backend._drain_items = drain_items
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ), mock.patch.object(common, "save_state", side_effect=save_state):
            backend.close()

        self.assertEqual(
            events, ["stop", "drain", ("save", 1, True), "release"]
        )
        self.assertFalse(lock.acquired)
        self.assertEqual(ollama.history["total"]["n"], 1)

    def test_late_non_stop_and_stop_lines_do_not_reopen_request(self):
        ts = time.time() - 100
        lines = self.request_lines(ts)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines:
                ollama.handle(line)
            # Non-identical, late lines must not create a phantom request or
            # change an already completed request.
            ollama.handle(lines[1].replace("10.0 ms", "11.0 ms").replace(
                f"{ts + 1:.6f}", f"{ts + 4:.6f}"
            ))
            ollama.handle(lines[2].replace("20.0 ms", "21.0 ms").replace(
                f"{ts + 2:.6f}", f"{ts + 5:.6f}"
            ))
            ollama.handle(lines[3].replace(f"{ts + 3:.6f}", f"{ts + 6:.6f}"))
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.pending, {})
        self.assertEqual(len(ollama.done), 1)

    def test_stale_lines_cannot_overwrite_a_reused_task(self):
        ts = time.time() - 100
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=2000, output=200)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first:
                ollama.handle(line)
            ollama.handle(second[0])
            ollama.handle(second[1])
            # Even non-identical, late lines from the old request must not
            # change the new request with the same task ID.
            ollama.handle(first[2].replace("20.0 ms", "21.0 ms").replace(
                f"{ts + 2:.6f}", f"{ts + 4:.6f}"
            ))
            ollama.handle(first[3].replace(
                f"{ts + 3:.6f}", f"{ts + 5:.6f}"
            ))
            for line in second[2:]:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 3000)
        self.assertEqual(ollama.history["total"]["out"], 300)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertEqual(ollama.pending, {})

    def test_new_prompt_records_previous_pending_as_incomplete(self):
        ts = time.time() - 100
        first = self.request_lines(ts, prompt=1000, output=100)
        second = self.request_lines(ts + 10, prompt=2000, output=200)
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in first[:2]:
                ollama.handle(line)
            for line in second:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 2)
        self.assertEqual(ollama.history["total"]["in"], 3000)
        self.assertEqual(ollama.history["total"]["out"], 200)
        self.assertEqual(ollama.history["total"]["incomplete"], 1)
        self.assertEqual(ollama.history["total"]["unpriced"], 1)
        self.assertAlmostEqual(ollama.history["total"]["eur"], 0.000357)
        self.assertEqual(ollama.pending, {})

    def test_duplicate_runner_start_is_tracked_once(self):
        ts = time.time() - 100
        line = (
            f"{ts:.6f} host ollama: time=2026-12-21T00:00:00+01:00 "
            "level=INFO source=llama_server.go:494 msg=\"starting llama-server\" "
            "cmd=\"/usr/local/lib/ollama/llama-server --model "
            "/models/sha256-abcdef --port 35933 -c 128 -np 1\""
        )
        with mock.patch.object(ollama, "name_of_blob", return_value="m"):
            ollama.handle(line)
            ollama.handle(line)
        self.assertEqual(len(ollama.log_runners), 1)

    def test_stop_without_token_lines_is_an_incomplete_request(self):
        ts = time.time() - 10
        with mock.patch.object(ollama, "model_of", return_value="m"):
            ollama.handle(self.journal_line(ts, "stop processing: n_tokens = 0"))
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["incomplete"], 1)
        self.assertEqual(ollama.history["total"]["eur"], 0)

    def test_late_model_resolution_updates_pending_request(self):
        key = (0, 1)
        ollama.pending[key] = {"slot": 0, "model": "?", "start": 1}
        ollama.assigned[key] = "?"
        ollama.task_model[key] = "mistral-small-4-oc"
        ollama.runners = [{"name": "mistral-small-4-oc", "port": 1, "np": 1}]
        ollama._last_poll = time.time()
        self.assertEqual(
            ollama.model_of(0, 1, True, False), "mistral-small-4-oc"
        )
        self.assertEqual(
            ollama.pending[key]["model"], "mistral-small-4-oc"
        )
        self.assertEqual(ollama.assigned[key], "mistral-small-4-oc")

    def test_new_prompt_clears_an_old_unknown_assignment(self):
        key = (0, 1)
        ollama.assigned[key] = "?"
        ollama.task_model[key] = "mistral-small-4-oc"
        ollama.runners = [{"name": "mistral-small-4-oc", "port": 1, "np": 1}]
        ollama._last_poll = time.time()
        self.assertEqual(
            ollama.model_of(0, 1, True, True), "mistral-small-4-oc"
        )
        self.assertEqual(ollama.assigned[key], "mistral-small-4-oc")

    def test_new_prompt_discards_stale_live_model_mapping(self):
        ts = time.time() - 100
        key = (0, 1)
        ollama.START = 0  # also give historical test lines live behavior
        ollama.runners = [
            {"name": "old-model", "port": 1, "np": 1},
            {"name": "new-model", "port": 2, "np": 1},
        ]
        ollama.task_model[key] = "old-model"
        ollama.guess_model[key] = "old-model"
        ollama.assigned[key] = "old-model"
        ollama._last_poll = time.time()
        with mock.patch.object(ollama, "poll_slots") as poll:
            ollama.handle(self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
            ))
            poll.assert_not_called()
        self.assertEqual(ollama.pending[key]["model"], "?")
        self.assertNotIn(key, ollama.task_model)

        # Only a later, unambiguous live assignment may name the pending
        # request; the old model assignment is no longer authoritative.
        ollama.task_model[key] = "new-model"
        ollama.handle(self.journal_line(
            ts + 1,
            "prompt eval time = 10.0 ms / 1000 tokens, "
            "100.0 tokens per second",
        ))
        self.assertEqual(ollama.pending[key]["model"], "new-model")

    def test_new_prompt_keeps_fresh_runner_heuristic(self):
        ts = time.time() - 100
        key = (0, 1)
        ollama.log_runners = [{
            "name": "mistral-small-4-oc", "nctx": 128, "last_task": -1,
        }]
        ollama.guess_model[key] = "old-model"
        ollama.handle(self.journal_line(
            ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
        ))
        self.assertEqual(
            ollama.pending[key]["model"], "mistral-small-4-oc"
        )
        self.assertEqual(
            ollama.guess_model[key], "mistral-small-4-oc"
        )

    def test_progress_only_request_keeps_known_tokens_without_cost(self):
        ts = time.time() - 100
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 1000"
            ),
            self.journal_line(
                ts + 1,
                "prompt processing, n_tokens = 900, progress = 0.90, "
                "3.22 s / 100.0 tokens per second",
            ),
            self.journal_line(
                ts + 2, "n_gen = 80, tg = 5.0 t/s, tg_3s = 4.0"
            ),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines:
                ollama.handle(line)
            ollama._finish_pending((0, 1), ts + 3)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000)
        self.assertEqual(ollama.history["total"]["out"], 80)
        self.assertEqual(ollama.history["total"]["incomplete"], 1)
        self.assertEqual(ollama.history["total"]["unpriced"], 1)
        self.assertEqual(ollama.history["total"]["eur"], 0)
        self.assertEqual(ollama.pending, {})

    def test_final_eval_values_override_progress_without_double_counting(self):
        ts = time.time() - 100
        lines = [
            self.journal_line(
                ts, "new prompt, n_ctx_slot = 128, task.n_tokens = 900"
            ),
            self.journal_line(
                ts + 1,
                "prompt processing, n_tokens = 900, progress = 0.90, "
                "3.22 s / 100.0 tokens per second",
            ),
            self.journal_line(
                ts + 2, "n_gen = 80, tg = 5.0 t/s, tg_3s = 4.0"
            ),
            self.journal_line(
                ts + 3,
                "prompt eval time = 10.0 ms / 1000 tokens, "
                "100.0 tokens per second",
            ),
            self.journal_line(
                ts + 4,
                "eval time = 20.0 ms / 100 tokens, 25.0 tokens per second",
            ),
            self.journal_line(ts + 5, "stop processing: n_tokens = 100"),
        ]
        with mock.patch.object(
            ollama, "model_of", return_value="mistral-small-4-oc"
        ):
            for line in lines + lines:
                ollama.handle(line)
        self.assertEqual(ollama.history["total"]["n"], 1)
        self.assertEqual(ollama.history["total"]["in"], 1000)
        self.assertEqual(ollama.history["total"]["out"], 100)
        self.assertEqual(ollama.history["total"]["incomplete"], 0)
        self.assertAlmostEqual(ollama.history["total"]["eur"], 0.0001785)

    def test_render_uses_supplied_history_for_today(self):
        date = time.strftime("%Y-%m-%d")
        supplied = copy.deepcopy(ollama.history)
        supplied["days"][date] = common.empty_usage()
        supplied["days"][date].update(n=7, **{"in": 2000, "out": 3000, "eur": 0.01})
        supplied["total"] = copy.deepcopy(supplied["days"][date])
        ollama.history["days"][date] = common.empty_usage()
        ollama.history["days"][date].update(n=99, **{"in": 9000, "out": 9000, "eur": 0.99})
        output = io.StringIO()
        with mock.patch.object(common, "system_header", return_value=[]), \
                mock.patch.object(ollama.sys, "stdout", new=output):
            ollama.render("test", ollama_history=supplied, vllm_history={})
        text = output.getvalue()
        self.assertIn(
            "today ≥0.0100€ · week ≥0.0100€ · total ≥0.0100€", text
        )
        self.assertNotIn("O 0.0100€ +", text)
        self.assertNotIn("0.9900€", text)
        self.assertNotIn("2k In", text)


class DurableHistoryTests(unittest.TestCase):
    @staticmethod
    def fake_process(lines):
        process = mock.Mock()
        process.stdout = io.StringIO("\n".join(lines) + "\n")
        process.wait.return_value = 0
        return process

    def test_boot_change_preserves_ollama_buckets_and_clears_position(self):
        saved = ollama._new_history()
        saved.update(
            boot=10,
            journal_last=20,
            journal_cursor="old-cursor",
            total={"eur": 0.123, "n": 4},
            models={"m": {"eur": 0.123, "n": 4}},
            days={"2026-12-20": {"eur": 0.123, "n": 4}},
        )
        result = ollama._normalize_history(saved, boot=30)
        self.assertEqual(result["total"]["eur"], 0.123)
        self.assertEqual(result["models"]["m"]["eur"], 0.123)
        self.assertEqual(result["models"]["m"]["n"], 4)
        self.assertEqual(result["days"]["2026-12-20"]["eur"], 0.123)
        self.assertEqual(result["days"]["2026-12-20"]["n"], 4)
        self.assertEqual(result["boot"], 30)
        self.assertIsNone(result["journal_last"])
        self.assertIsNone(result["journal_cursor"])
        self.assertGreater(sum(result["day_gaps"].values()), 0)

    def test_collect_history_accounts_only_after_saved_timestamp(self):
        ts = time.time() - 100
        boot = ts - 1000
        old_lines = OllamaStatisticsTests.request_lines(
            ts, prompt=1000, output=100
        )
        new_lines = OllamaStatisticsTests.request_lines(
            ts + 10, prompt=2000, output=200, task=2
        )
        lines = old_lines + new_lines + ["-- cursor: new-cursor"]
        saved = ollama._new_history()
        saved.update(
            boot=boot,
            journal_first=ts,
            journal_last=ts + 3,
            journal_cursor="old-cursor",
            total={"eur": 0.01, "n": 1},
            models={"old": {"eur": 0.01, "n": 1}},
            days={"2026-12-20": {"eur": 0.01, "n": 1}},
        )
        states = [copy.deepcopy(saved)]

        def load_state(name):
            self.assertEqual(name, "ollama-history")
            return copy.deepcopy(states[0])

        with mock.patch.object(common, "boot_time", return_value=boot), \
                mock.patch.object(common, "load_current_state", side_effect=load_state), \
                mock.patch.object(ollama, "blob_names", return_value={}), \
                mock.patch.object(ollama, "model_of", return_value="mistral-small-4-oc"), \
                mock.patch.object(
                    ollama.subprocess, "Popen",
                    side_effect=[self.fake_process(lines), self.fake_process(lines)],
                ):
            first = ollama.collect_history()
            states[0] = copy.deepcopy(first)
            second = ollama.collect_history()

        self.assertEqual(first["errors"], 0)
        self.assertEqual(first["total"]["n"], 2)
        self.assertAlmostEqual(first["total"]["eur"], 0.010357)
        self.assertEqual(first["models"]["old"]["eur"], 0.01)
        self.assertEqual(first["journal_cursor"], "new-cursor")
        # A second identical journal read is context only and cannot double
        # count either the old request or the newly added request.
        self.assertEqual(second["total"], first["total"])
        self.assertEqual(second["models"], first["models"])
        self.assertEqual(second["days"], first["days"])

    def test_history_children_serialize_reload_modify_save(self):
        """Two children cannot overwrite each other's newly saved request."""
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = pathlib.Path(directory)
            state_dir = root / "state"
            state_dir.mkdir()
            initial = ollama._new_history()
            (state_dir / "ollama-history.json").write_text(
                json.dumps(initial), encoding="utf-8"
            )
            wrapper = root / "child.py"
            wrapper.write_text(textwrap.dedent(f"""
                import glob
                import os
                import sys
                import time

                sys.path.insert(0, {str(ROOT)!r})
                import llm_top_common as common
                import llm_top_ollama as ollama

                def collect_history():
                    # Simulate a request update from a freshly loaded snapshot.
                    # The arrival markers make an unlocked pair overlap while
                    # the locked pair must perform the second reload afterwards.
                    state = common.load_current_state("ollama-history")
                    state["total"]["n"] += 1
                    marker = os.path.join(
                        os.environ["LLM_TOP_TEST_DIR"], sys.argv[1]
                    )
                    with open(marker, "w"):
                        pass
                    deadline = time.monotonic() + 1
                    while time.monotonic() < deadline:
                        arrivals = glob.glob(os.path.join(
                            os.environ["LLM_TOP_TEST_DIR"], "ready-*"
                        ))
                        if len(arrivals) >= 2:
                            break
                        time.sleep(0.01)
                    return state

                ollama.collect_history = collect_history
                sys.exit(ollama._history_main())
            """).lstrip(), encoding="utf-8")
            env = os.environ.copy()
            env.update(
                LLM_TOP_STATE_DIR=str(state_dir),
                LLM_TOP_TEST_DIR=str(root),
            )
            processes = [
                subprocess.Popen(
                    [sys.executable, str(wrapper), f"ready-{index}"],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True,
                )
                for index in range(2)
            ]
            try:
                for process in processes:
                    output, error = process.communicate(timeout=10)
                    self.assertEqual(process.returncode, 0, output + error)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                    process.wait()
            saved = json.loads(
                (state_dir / "ollama-history.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["total"]["n"], 2)

    def test_missing_journal_position_does_not_invent_history(self):
        ts = time.time() - 100
        saved = ollama._new_history()
        saved.update(
            boot=ts - 1000,
            total={"eur": 0.01, "n": 1},
            journal_last=None,
        )
        lines = OllamaStatisticsTests.request_lines(ts)
        with mock.patch.object(common, "boot_time", return_value=ts - 1000), \
                mock.patch.object(common, "load_current_state", return_value=saved), \
                mock.patch.object(ollama, "blob_names", return_value={}), \
                mock.patch.object(ollama, "model_of", return_value="m"), \
                mock.patch.object(
                    ollama.subprocess, "Popen",
                    return_value=self.fake_process(lines),
                ):
            result = ollama.collect_history()
        self.assertEqual(result["total"]["eur"], 0.01)
        self.assertEqual(result["total"]["n"], 1)
        self.assertGreater(sum(result["day_gaps"].values()), 0)

    def test_vllm_boot_change_keeps_total_but_discards_snapshot(self):
        saved = vllm._new_history()
        saved.update(
            boot=10,
            total={"eur": 0.456, "n": 7},
            last_snapshot={"ts": 20, "counters": []},
        )
        saved["coverage"]["snapshots"] = 2
        with mock.patch.object(common, "boot_time", return_value=30):
            tracker = vllm.UsageTracker(state=saved)
        self.assertEqual(tracker.history()["total"]["eur"], 0.456)
        self.assertEqual(tracker.history()["total"]["n"], 7)
        self.assertEqual(tracker.history()["boot"], 30)
        self.assertIsNone(tracker.history()["last_snapshot"])
        self.assertIsNone(tracker.previous)
        self.assertGreater(sum(tracker.history()["day_gaps"].values()), 0)


class RendererTests(unittest.TestCase):
    @staticmethod
    def usage(n=0, input_tokens=0, output_tokens=0, eur=0.0,
              unpriced=0, unknown=0, incomplete=0):
        value = common.empty_usage()
        value.update(
            n=n, eur=eur, unpriced=unpriced, unknown=unknown,
            incomplete=incomplete, **{"in": input_tokens, "out": output_tokens}
        )
        return value

    def histories(self):
        date = time.strftime("%Y-%m-%d")
        ts = time.time() - 3600
        o_usage = self.usage(
            n=2, input_tokens=3000, output_tokens=200, eur=0.001,
            unpriced=1, incomplete=1,
        )
        v_usage = self.usage(
            n=1, input_tokens=1000000, output_tokens=500000, eur=0.002
        )
        o_history = {
            "total": o_usage,
            "models": {"mistral-small-4-oc": copy.deepcopy(o_usage)},
            "days": {date: copy.deepcopy(o_usage)},
            "boot": 1797713935,
            "first": ts,
            "last": ts + 60,
            "journal_first": ts,
            "journal_last": ts + 60,
            "errors": 0,
        }
        v_history = vllm._new_history()
        v_history.update(
            boot=1797713935,
            total=copy.deepcopy(v_usage),
            models={"nemochonk-nano": copy.deepcopy(v_usage)},
            days={date: copy.deepcopy(v_usage)},
            first=ts,
            last=ts + 60,
            day_gaps={date: 2},
        )
        v_history["coverage"].update(
            snapshots=3, first=ts, last=ts + 60, boundaries=1
        )
        return o_history, v_history

    @staticmethod
    def vllm_monitor(history):
        monitor = mock.Mock()
        monitor.models = []
        monitor.version = ""
        monitor.load = None
        monitor.url = "http://vllm"
        monitor.error = None
        monitor.samples = {}
        monitor.tracker = vllm.RateTracker()
        monitor.usage = vllm.UsageTracker(state=history)
        monitor.groups.return_value = []
        return monitor

    def test_ollama_renderer_shows_compact_combined_costs(self):
        o_history, v_history = self.histories()
        output = io.StringIO()
        with mock.patch.object(common, "system_header", return_value=[]), \
                mock.patch.object(ollama.sys, "stdout", new=output):
            ollama.render(
                "test", ollama_history=o_history, vllm_history=v_history
            )
        text = output.getvalue()
        self.assertIn(
            "today ≥0.0030€ · week ≥0.0030€ · total ≥0.0030€", text
        )
        self.assertNotIn("O 0.0010€ +", text)
        self.assertNotIn("Subtotal · boot", text)
        self.assertNotIn("measurement gaps:", text)
        self.assertNotIn("Ollama models:", text)
        self.assertNotIn("vLLM days:", text)
        self.assertNotIn("{RST}", text)
        self.assertIn("t/s Avg t/s", text)
        self.assertIn("t/s Draft", text)
        self.assertNotIn("t/sAvg", text)
        self.assertNotIn("t/sDraft", text)
        headers = [
            line for line in text.splitlines()
            if line.startswith(("Model", "Time"))
        ]
        self.assertTrue(headers)
        self.assertEqual({len(line) for line in headers}, {63})

    def test_ollama_live_hourly_uses_current_rate_without_repricing(self):
        o_history, v_history = self.histories()
        before_o = copy.deepcopy(o_history)
        before_v = copy.deepcopy(v_history)
        now = time.time()
        runners = [{"name": "nemochonk-nano", "port": 11434, "np": 1}]
        slots = {
            ("nemochonk-nano", 0): {
                "state": "gen", "ts": now, "tg3": 100.0,
                "tg": 90.0, "n_gen": 1000,
            }
        }
        with mock.patch.object(ollama, "runners", runners), \
                mock.patch.object(ollama, "slots", slots), \
                mock.patch.object(ollama, "done", []), \
                mock.patch.object(common, "system_header", return_value=[]), \
                mock.patch.object(common, "write_frame") as write:
            ollama.render(
                "test", ollama_history=o_history, vllm_history=v_history
            )
        text = "\n".join(
            common.ANSI_ESCAPE.sub("", line)
            for line in write.call_args.args[0]
        )
        self.assertIn("API cost now", text)
        # 100 output tokens/s × 0.21675 EUR/M × 3600 = 0.07803 EUR/h.
        self.assertIn("0.0780€/h", text)
        self.assertEqual(o_history, before_o)
        self.assertEqual(v_history, before_v)

    def test_vllm_renderer_uses_fresh_ollama_history_once(self):
        o_history, v_history = self.histories()
        stale = copy.deepcopy(o_history)
        stale["total"] = self.usage(n=99, eur=9.0)
        collector = mock.Mock()
        collector.current.return_value = o_history
        collector.error = None
        output = io.StringIO()
        with mock.patch.object(vllm, "system_header", return_value=[]), \
                mock.patch.object(ollama, "history_collector", return_value=collector), \
                mock.patch.object(common, "load_current_state", return_value=stale), \
                mock.patch.object(vllm.sys, "stdout", new=output):
            vllm.render(self.vllm_monitor(v_history))
        text = output.getvalue()
        self.assertIn(
            "today ≥0.0030€ · week ≥0.0030€ · total ≥0.0030€", text
        )
        self.assertNotIn("O 0.0010€ +", text)
        self.assertNotIn("9.0000€", text)
        self.assertNotIn("Ollama models:", text)
        self.assertNotIn("{RST}", text)
        self.assertNotIn("Completed requests", text)
        self.assertNotIn("harmonic mean", text)
        self.assertNotIn("Eng", text)
        self.assertIn("Model         Run Wait Out t/s Avg 60s Avg 5m", text)
        headers = [
            line for line in text.splitlines() if line.startswith("Model")
        ]
        self.assertTrue(headers)
        self.assertEqual({len(line) for line in headers}, {63})
        collector.start.assert_called_once_with()

    def test_vllm_renderer_shows_three_distinct_output_windows(self):
        monitor = self.vllm_monitor(vllm._new_history())
        monitor.groups.return_value = [("m", "0")]
        for stamp, value in [(0, 0), (240, 2400), (297, 2970), (300, 3600)]:
            monitor.samples = vllm.parse_metrics(
                metric("vllm:generation_tokens_total", value))
            monitor.tracker.add(monitor.samples, stamp)
        collector = mock.Mock(error=None)
        collector.current.return_value = {}
        with mock.patch.object(vllm, "system_header", return_value=[]), \
                mock.patch.object(ollama, "history_collector", return_value=collector), \
                mock.patch.object(common, "write_frame") as write:
            vllm.render(monitor)
        lines = [common.ANSI_ESCAPE.sub("", line) for line in write.call_args.args[0]]
        row = next(line for line in lines if line.startswith("m "))
        self.assertEqual(row.split()[3:6], ["210.0", "20.0", "12.0"])
        self.assertEqual(len(row), 63)

    def test_vllm_live_hourly_uses_current_rates_without_repricing(self):
        o_history, v_history = self.histories()
        monitor = self.vllm_monitor(v_history)
        monitor.models = ["nemochonk-nano"]
        monitor.groups.return_value = [("nemochonk-nano", "0")]

        def samples(prompt, cached, generation):
            text = "process_start_time_seconds 100\n"
            for name, value in (
                ("vllm:prompt_tokens_total", prompt),
                ("vllm:prompt_tokens_cached_total", cached),
                ("vllm:generation_tokens_total", generation),
            ):
                text += metric(name, value, model="nemochonk-nano")
            return vllm.parse_metrics(text)

        monitor.tracker.add(samples(0, 0, 0), 0)
        monitor.samples = samples(400, 80, 200)
        monitor.tracker.add(monitor.samples, 4)
        collector = mock.Mock(error=None)
        collector.current.return_value = o_history
        before_o = copy.deepcopy(o_history)
        before_v = copy.deepcopy(monitor.usage.history())
        with mock.patch.object(vllm, "system_header", return_value=[]), \
                mock.patch.object(ollama, "history_collector", return_value=collector), \
                mock.patch.object(common, "write_frame") as write:
            vllm.render(monitor)
        text = "\n".join(
            common.ANSI_ESCAPE.sub("", line)
            for line in write.call_args.args[0]
        )
        self.assertIn("API cost now", text)
        # Live rates are 100 prompt, 20 cached, and 50 output tokens/s.
        self.assertIn("0.0615€/h", text)
        self.assertEqual(o_history, before_o)
        self.assertEqual(monitor.usage.history(), before_v)

    def test_vllm_renderer_marks_missing_histories(self):
        history = vllm._new_history()
        collector = mock.Mock()
        collector.current.return_value = {}
        collector.error = None
        output = io.StringIO()
        with mock.patch.object(vllm, "system_header", return_value=[]), \
                mock.patch.object(ollama, "history_collector", return_value=collector), \
                mock.patch.object(vllm.sys, "stdout", new=output):
            vllm.render(self.vllm_monitor(history))
        text = output.getvalue()
        self.assertIn("today … · week … · total …", text)
        self.assertNotIn("O … +", text)
        self.assertNotIn("{RST}", text)


class UsageTrackerTests(unittest.TestCase):
    def setUp(self):
        self.save = mock.patch.object(common, "save_state")
        self.save.start()
        self.addCleanup(self.save.stop)

    @staticmethod
    def timestamp(day, hour, minute=0):
        return time.mktime((2026, 12, day, hour, minute, 0, 0, 0, -1))

    @staticmethod
    def date_at(ts):
        return time.strftime("%Y-%m-%d", time.localtime(ts))

    @staticmethod
    def samples(prompt=0, cached=0, generation=0, requests=0,
                model="nemochonk-nano", start=100):
        text = (
            metric("vllm:prompt_tokens_total", prompt, model=model)
            + metric("vllm:prompt_tokens_cached_total", cached, model=model)
            + metric("vllm:generation_tokens_total", generation, model=model)
            + metric("vllm:request_success_total", requests, model=model)
        )
        if start is not None:
            text += f"process_start_time_seconds {start}\n"
        return vllm.parse_metrics(text)

    def tracker(self):
        return vllm.UsageTracker(state=vllm._new_history())

    def test_baseline_cache_prices_and_persistent_delta(self):
        tracker = self.tracker()
        first = self.timestamp(20, 12)
        second = self.timestamp(20, 12, 1)
        tracker.add(self.samples(), now=first, server_start=100)
        date = self.date_at(first)
        self.assertEqual(tracker.today_gap(date), 1)
        self.assertEqual(tracker.today(date)["n"], 0)

        tracker.add(
            self.samples(prompt=1000000, cached=200000,
                         generation=500000, requests=2),
            now=second, server_start=100,
        )
        # Current T3 overrides: USD/M input 0.08925, cache read 0.010625,
        # output 0.255, converted at 1 USD = 0.85 EUR.
        expected = 0.17087125
        self.assertEqual(tracker.today(date)["n"], 2)
        self.assertEqual(tracker.today(date)["in"], 1000000)
        self.assertEqual(tracker.today(date)["out"], 500000)
        self.assertAlmostEqual(tracker.today(date)["eur"], expected)
        self.assertAlmostEqual(tracker.history()["total"]["eur"], expected)

        # A new tracker resumes at this snapshot and does not count the
        # already accounted period again.
        restored = vllm.UsageTracker(state=copy.deepcopy(tracker.history()))
        third = self.timestamp(20, 12, 2)
        restored.add(
            self.samples(prompt=2000000, cached=200000,
                         generation=700000, requests=3),
            now=third, server_start=100,
        )
        self.assertEqual(restored.today(date)["n"], 3)
        self.assertEqual(restored.today(date)["in"], 2000000)
        self.assertEqual(restored.today(date)["out"], 700000)

    def test_restart_starts_a_new_baseline_without_estimating(self):
        tracker = self.tracker()
        times = [self.timestamp(20, 10, minute) for minute in range(4)]
        tracker.add(self.samples(), now=times[0], server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1),
            now=times[1], server_start=100,
        )
        before_restart = copy.deepcopy(tracker.history()["total"])
        tracker.add(
            self.samples(prompt=10, generation=1, requests=1),
            now=times[2], server_start=200,
        )
        self.assertEqual(tracker.history()["total"], before_restart)
        self.assertEqual(tracker.history()["coverage"]["restarts"], 1)
        tracker.add(
            self.samples(prompt=2000, generation=200, requests=2),
            now=times[3], server_start=200,
        )
        self.assertEqual(tracker.history()["total"]["n"], 2)
        self.assertEqual(tracker.history()["total"]["in"], 2990)
        self.assertEqual(tracker.history()["total"]["out"], 299)
        self.assertGreater(tracker.today_gap(self.date_at(times[-1])), 0)

    def test_midnight_delta_is_not_assigned_to_a_day(self):
        tracker = self.tracker()
        before = self.timestamp(20, 23, 59)
        after = self.timestamp(21, 0, 1)
        tracker.add(self.samples(), now=before, server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1),
            now=after, server_start=100,
        )
        self.assertEqual(tracker.history()["total"]["n"], 1)
        self.assertEqual(tracker.history()["days"], {})
        self.assertEqual(tracker.history()["coverage"]["boundaries"], 1)
        self.assertGreater(tracker.today_gap(self.date_at(before)), 0)
        self.assertGreater(tracker.today_gap(self.date_at(after)), 0)

    def test_missing_snapshot_invalidates_the_next_delta(self):
        tracker = self.tracker()
        times = [self.timestamp(20, 12, minute) for minute in range(4)]
        tracker.add(self.samples(), now=times[0], server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1),
            now=times[1], server_start=100,
        )
        expected = copy.deepcopy(tracker.history()["total"])
        tracker.add({}, now=times[2], server_start=100)
        tracker.add(
            self.samples(prompt=5000, generation=500, requests=5),
            now=times[3], server_start=100,
        )
        self.assertEqual(tracker.history()["total"], expected)
        self.assertGreater(tracker.history()["coverage"]["incomplete"], 0)
        self.assertGreater(tracker.today_gap(self.date_at(times[-1])), 0)

    def test_unpriced_and_unknown_models_are_not_given_a_cost(self):
        tracker = self.tracker()
        first = self.timestamp(20, 12)
        second = self.timestamp(20, 12, 1)
        tracker.add(self.samples(model="not-priced"), now=first, server_start=100)
        tracker.add(
            self.samples(prompt=1000, generation=100, requests=1,
                         model="not-priced"),
            now=second, server_start=100,
        )
        self.assertEqual(tracker.history()["total"]["eur"], 0)
        self.assertEqual(tracker.history()["total"]["unpriced"], 1)
        self.assertEqual(tracker.history()["total"]["unknown"], 0)

        unknown = self.tracker()
        unknown.add(self.samples(model="?"), now=first, server_start=100)
        unknown.add(
            self.samples(prompt=1000, generation=100, requests=1, model="?"),
            now=second, server_start=100,
        )
        self.assertEqual(unknown.history()["total"]["unknown"], 1)
        self.assertEqual(unknown.history()["total"]["eur"], 0)


class BackendSwitchTests(unittest.TestCase):
    def test_switch_command_uses_existing_script(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(
                    main.subprocess, "run", return_value=mock.Mock(returncode=0)
                ) as run, \
                mock.patch.object(main, "detect_backend") as detect:
            self.assertEqual(main.main(["switch", "vllm"]), 0)
        run.assert_called_once_with(["/switch/run_vllm"], check=False)
        detect.assert_not_called()

    def test_switch_option_is_an_alias(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(
                    main.subprocess, "run", return_value=mock.Mock(returncode=0)
                ) as run:
            self.assertEqual(main.main(["--switch", "ollama"]), 0)
        run.assert_called_once_with(["/switch/run_ollama"], check=False)

    def test_failed_switch_returns_an_error(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(
                    main.subprocess, "run", return_value=mock.Mock(returncode=1)
                ):
            with self.assertRaises(SystemExit) as raised:
                main.main(["switch", "ollama"])
        self.assertEqual(raised.exception.code, 1)


class InteractiveSwitchTests(unittest.TestCase):
    def test_backend_shortcuts_are_not_mapped(self):
        for key in ("\x0f", "\x16", "o", "O", "v", "V", "q", "Q"):
            self.assertIsNone(main.key_action(key))
        self.assertIsNone(main.key_action(None))

    def test_control_hint_names_only_menu(self):
        hint = common.control_hint()
        self.assertEqual(hint, f"{common.HINT}←=Menu{common.RST}")
        self.assertNotIn("Q=Quit", hint)
        self.assertNotIn("Ctrl+O", hint)
        self.assertNotIn("Ctrl+V", hint)

    def test_once_run_uses_plain_output(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.failed = False
        terminal = mock.MagicMock()
        output = io.StringIO()
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main.sys, "stdout", new=output):
            result = main.run(backend, once=True, interactive=True)
        self.assertEqual(result, 0)
        backend.render.assert_called_once_with(plain=True)
        terminal.__enter__.assert_called_once_with()
        terminal.close.assert_called_once_with()
        self.assertNotIn("\x1b", output.getvalue())

    def test_redirected_output_also_uses_plain_mode(self):
        backend = mock.Mock()
        backend.name = "ollama"
        output = io.StringIO()
        with mock.patch.object(
                main, "read_key", side_effect=KeyboardInterrupt()), \
                mock.patch.object(main.sys, "stdout", new=output):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        backend.render.assert_called_once_with(plain=True)
        self.assertNotIn("\x1b", output.getvalue())

    def test_run_ignores_removed_backend_shortcuts(self):
        backend = mock.Mock()
        backend.name = "vllm"
        terminal = mock.MagicMock()
        output = io.StringIO()
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(
                    main, "read_key",
                    side_effect=["\x0f", "\x16", "q", "Q", KeyboardInterrupt()],
                ), \
                mock.patch.object(main.sys, "stdout", new=output):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        backend.close.assert_called_once_with()
        terminal.__enter__.assert_called_once_with()
        terminal.close.assert_called_once_with()

    def test_run_quits_on_menu_quit(self):
        backend = mock.Mock()
        backend.name = "ollama"
        backend.failed = False
        terminal = mock.MagicMock()
        keys = ["\x1b[D", "\x1b[A", "\r"]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main.common, "write_frame"), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        backend.close.assert_called_once_with()
        terminal.close.assert_called_once_with()

    def assert_confirmation_bold(self, write_frame, marker):
        """Every non-empty line of the confirmation frame must be bold."""
        confirm = next(
            "\n".join(call.args[0]) for call in write_frame.call_args_list
            if marker in common.ANSI_ESCAPE.sub(
                "", "\n".join(call.args[0])
            )
        )
        self.assertTrue(all(
            common.BOLD in line for line in confirm.splitlines() if line
        ))

    def test_menu_switch_asks_for_enter_confirmation(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        # Open the menu, move to "Switch to Ollama", confirm with Enter.
        keys = ["\x1b[D", "\x1b[A", "\r", "\r"]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertIsInstance(result, main.SwitchRequest)
        self.assertEqual((result.target, result.model), ("ollama", None))
        frames = [common.ANSI_ESCAPE.sub("", "\n".join(call.args[0]))
                  for call in write_frame.call_args_list]
        self.assertTrue(any("Switch to Ollama?" in frame for frame in frames))
        self.assertTrue(any("Enter confirm" in frame for frame in frames))
        self.assertTrue(any("f force" in frame for frame in frames))
        self.assertFalse(result.force)
        self.assert_confirmation_bold(write_frame, "Switch to Ollama?")
        backend.close.assert_called_once_with()
        terminal.close.assert_called_once_with()

    def test_menu_switch_force_requires_separate_confirmation(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        # Select Ollama, choose force with f, then confirm the warning with Enter.
        keys = ["\x1b[D", "\x1b[A", "\r", "f", "\r"]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertIsInstance(result, main.SwitchRequest)
        self.assertEqual((result.target, result.model), ("ollama", None))
        self.assertTrue(result.force)
        frames = [common.ANSI_ESCAPE.sub("", "\n".join(call.args[0]))
                  for call in write_frame.call_args_list]
        force_frame = next(frame for frame in frames if "Force switch to Ollama?" in frame)
        self.assertIn("Running and queued requests will be cancelled.", force_frame)
        self.assertIn("Enter/y confirm force", force_frame)
        self.assert_confirmation_bold(write_frame, "Force switch to Ollama?")

    def test_force_confirmation_escape_cancels_switch(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        # Choosing force and then Escape must not return a switch request.
        keys = ["\x1b[D", "\x1b[A", "\r", "f", "\x1b", KeyboardInterrupt()]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        frames = [common.ANSI_ESCAPE.sub("", "\n".join(call.args[0]))
                  for call in write_frame.call_args_list]
        self.assertTrue(any("Force switch to Ollama?" in frame for frame in frames))
        self.assertTrue(frames[-1].startswith("Menu"))

    def test_switch_confirmation_left_arrow_returns_to_menu(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        # Open the confirmation for "Switch to Ollama", go back with the
        # left arrow; the menu stays open and Ctrl+C quits without a switch.
        keys = ["\x1b[D", "\x1b[A", "\r", "\x1b[D", KeyboardInterrupt()]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        frames = [common.ANSI_ESCAPE.sub("", "\n".join(call.args[0]))
                  for call in write_frame.call_args_list]
        self.assertTrue(any("Switch to Ollama?" in frame for frame in frames))
        self.assertTrue(frames[-1].startswith("Menu"))
        self.assert_confirmation_bold(write_frame, "Switch to Ollama?")

    def test_model_menu_switch_asks_for_enter_confirmation(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        # Open "Switch to vLLM" and confirm the first catalog model with
        # Enter; the overlay names the model and explains the API restriction.
        keys = ["\x1b[D", "\r", "\r", "\r"]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main, "refresh_models"), \
                mock.patch.dict(main.VLLM_MODELS, {"fresh": "Fresh Model"}, clear=True), \
                mock.patch.dict(
                    main.MENUS,
                    {"model_menu": (("fresh", "Fresh Model"), (None, "Back"))},
                ), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertIsInstance(result, main.SwitchRequest)
        self.assertEqual((result.target, result.model), ("vllm", "fresh"))
        frames = [common.ANSI_ESCAPE.sub("", "\n".join(call.args[0]))
                  for call in write_frame.call_args_list]
        self.assertTrue(any("Switch to Fresh Model?" in frame for frame in frames))
        self.assertTrue(any(
            "Only the selected model will be available via the API." in frame
            for frame in frames
        ))
        self.assert_confirmation_bold(write_frame, "Switch to Fresh Model?")
        self.assertFalse(result.force)

    def test_model_menu_force_preserves_model_and_requires_confirmation(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        keys = ["\x1b[D", "\r", "\r", "f", "y"]
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main, "refresh_models"), \
                mock.patch.dict(main.VLLM_MODELS, {"fresh": "Fresh Model"}, clear=True), \
                mock.patch.dict(
                    main.MENUS,
                    {"model_menu": (("fresh", "Fresh Model"), (None, "Back"))},
                ), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertIsInstance(result, main.SwitchRequest)
        self.assertEqual((result.target, result.model), ("vllm", "fresh"))
        self.assertTrue(result.force)
        frames = [common.ANSI_ESCAPE.sub("", "\n".join(call.args[0]))
                  for call in write_frame.call_args_list]
        self.assertTrue(any("Force switch to Fresh Model?" in frame for frame in frames))
        self.assertTrue(any(
            "Only the selected model will be available via the API." in frame
            for frame in frames
        ))

    def test_successful_interactive_switch_restarts_target_view(self):
        with mock.patch.object(main, "make_backend") as make, \
                mock.patch.object(
                    main, "run", side_effect=[main.SwitchRequest("ollama"), 0]
                ) as run, \
                mock.patch.object(main, "switch_backend", return_value=0) as switch, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run_monitor("vllm", "http://vllm")
        self.assertEqual(result, 0)
        self.assertEqual(
            make.call_args_list,
            [mock.call("vllm", "http://vllm"), mock.call("ollama", "http://vllm")],
        )
        switch.assert_called_once_with("ollama")
        self.assertEqual(run.call_args_list[1].kwargs["notice"], "Backend ollama active")

    def test_forced_interactive_switch_passes_force_to_script(self):
        with mock.patch.object(main, "make_backend") as make, \
                mock.patch.object(
                    main, "run",
                    side_effect=[
                        main.SwitchRequest("vllm", "fresh", force=True),
                        0,
                    ],
                ), \
                mock.patch.object(main, "switch_backend", return_value=0) as switch, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run_monitor("vllm", "http://vllm")
        self.assertEqual(result, 0)
        switch.assert_called_once_with("vllm", "fresh", force=True)
        self.assertEqual(
            make.call_args_list,
            [mock.call("vllm", "http://vllm"), mock.call("vllm", "http://vllm")],
        )

    def test_failed_interactive_switch_keeps_current_view(self):
        with mock.patch.object(main, "make_backend") as make, \
                mock.patch.object(
                    main, "run", side_effect=[main.SwitchRequest("ollama"), 0]
                ) as run, \
                mock.patch.object(
                    main, "switch_backend", side_effect=RuntimeError("Lock active")
                ), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run_monitor("vllm", "http://vllm")
        self.assertEqual(result, 0)
        self.assertEqual(
            make.call_args_list,
            [mock.call("vllm", "http://vllm"), mock.call("vllm", "http://vllm")],
        )
        self.assertIn("Lock active", run.call_args_list[1].kwargs["notice"])

    def test_force_requires_switch(self):
        with mock.patch.object(main.sys, "stderr", new=io.StringIO()), \
                self.assertRaises(SystemExit) as error:
            main.main(["--force"])
        self.assertEqual(error.exception.code, 2)

    def test_terminal_input_restores_saved_settings(self):
        terminal = main.TerminalInput()
        terminal.fd = 7
        terminal.original = ["saved"]
        with mock.patch.object(main.termios, "tcsetattr") as setattr_:
            terminal.close()
        setattr_.assert_called_once_with(7, main.termios.TCSADRAIN, ["saved"])


class MenuTests(unittest.TestCase):
    def setUp(self):
        self.saved_display = (
            common.display.graph_width,
            common.display.graph_height,
            common.display.graph_visible,
        )

    def tearDown(self):
        (
            common.display.graph_width,
            common.display.graph_height,
            common.display.graph_visible,
        ) = self.saved_display

    def test_arrow_and_menu_keys_are_mapped(self):
        for sequence, action in (
            ("\x1b[A", "up"), ("\x1b[B", "down"),
            ("\x1b[C", "right"), ("\x1b[D", "left"),
            ("\x1bOA", "up"), ("\x1bOB", "down"),
            ("\x1bOC", "right"), ("\x1bOD", "left"),
            ("\r", "enter"), ("\n", "enter"), ("\x1b", "escape"),
        ):
            self.assertEqual(main.key_action(sequence), action)

    def test_read_key_collects_a_complete_arrow_sequence(self):
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        stdin.fileno.return_value = 7
        ready = [([7], [], [])]
        with mock.patch.object(main.sys, "stdin", stdin), \
                mock.patch.object(main.select, "select", side_effect=ready * 3), \
                mock.patch.object(
                    main.os, "read", side_effect=[b"\x1b", b"[", b"D"]
                ):
            self.assertEqual(main.read_key(), "\x1b[D")

    def test_graph_settings_are_a_single_main_menu_item(self):
        self.assertEqual(
            [action for action, _ in main.MENU_ITEMS],
            ["ollama", "vllm", "graph", "kv", "quit"],
        )
        main_text = "\n".join(
            main.menu_lines("vllm", main.GRAPH_SETTINGS_INDEX)
        )
        self.assertIn("Graph settings", main_text)
        self.assertIn("Quit", main_text)
        self.assertNotIn("Graph narrower", main_text)
        self.assertEqual(
            main.GRAPH_MENU_ITEMS,
            (
                ("graph_width_down", "small"),
                ("graph_width_up", "wide"),
                ("graph_height_down", "short"),
                ("graph_height_up", "high"),
                ("graph_toggle", "Hide/show graph"),
                ("back", "Back"),
            ),
        )

        graph_text = "\n".join(
            main.menu_lines("vllm", 0, graph_menu=True)
        )
        for label in ("small", "wide", "short", "high", "Hide graph", "Back"):
            self.assertIn(label, graph_text)

    def test_menu_items_change_and_clamp_graph_settings(self):
        common.display.graph_width = 40
        common.display.graph_height = 10
        common.display.graph_visible = True

        main.activate_menu_item("graph_width_up", "vllm")
        self.assertEqual(common.display.graph_width, 44)
        main.activate_menu_item("graph_width_down", "vllm")
        self.assertEqual(common.display.graph_width, 40)
        main.activate_menu_item("graph_height_up", "vllm")
        self.assertEqual(common.display.graph_height, 11)
        main.activate_menu_item("graph_height_down", "vllm")
        self.assertEqual(common.display.graph_height, 10)
        main.activate_menu_item("graph_toggle", "vllm")
        self.assertFalse(common.display.graph_visible)
        main.activate_menu_item("graph_toggle", "vllm")
        self.assertTrue(common.display.graph_visible)

        common.display.graph_width = common.GRAPH_WIDTH_MIN
        main.activate_menu_item("graph_width_down", "vllm")
        self.assertEqual(common.display.graph_width, common.GRAPH_WIDTH_MIN)
        common.display.graph_width = common.GRAPH_WIDTH_MAX
        main.activate_menu_item("graph_width_up", "vllm")
        self.assertEqual(common.display.graph_width, common.GRAPH_WIDTH_MAX)
        common.display.graph_height = common.GRAPH_HEIGHT_MIN
        main.activate_menu_item("graph_height_down", "vllm")
        self.assertEqual(common.display.graph_height, common.GRAPH_HEIGHT_MIN)
        common.display.graph_height = common.GRAPH_HEIGHT_MAX
        main.activate_menu_item("graph_height_up", "vllm")
        self.assertEqual(common.display.graph_height, common.GRAPH_HEIGHT_MAX)

    def test_menu_backend_selection_returns_a_switch_request(self):
        result = main.activate_menu_item("ollama", "vllm")
        self.assertIsInstance(result, main.SwitchRequest)
        self.assertEqual(result.target, "ollama")
        self.assertEqual(main.activate_menu_item("vllm", "vllm"), "model_menu")
        self.assertEqual(main.activate_menu_item("quit", "vllm"), "quit")
        self.assertEqual(main.activate_menu_item("graph", "vllm"), "graph_menu")
        self.assertEqual(main.activate_menu_item("back", "vllm"), "main_menu")

    def test_run_graph_submenu_hides_graph_and_returns_to_main_menu(self):
        common.display.graph_visible = True
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = mock.Mock(url="http://remote:9000", error=None, swap_status="")
        backend.failed = False
        terminal = mock.MagicMock()
        keys = (
            ["\x1b[D", "\x1b[B", "\r"]
            + ["\x1b[B"] * 4
            + ["\r", "\x1b[D", "\x1b[D", KeyboardInterrupt()]
        )
        with mock.patch.object(main, "TerminalInput", return_value=terminal), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main, "stdout_isatty", return_value=False), \
                mock.patch.object(main.common, "write_frame") as write_frame, \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run(backend, interactive=True)
        self.assertEqual(result, 0)
        self.assertFalse(common.display.graph_visible)
        self.assertGreaterEqual(backend.render.call_count, 2)
        frames = [call.args[0] for call in write_frame.call_args_list]
        self.assertTrue(any(
            "Graph settings" in "\n".join(frame) for frame in frames
        ))
        last_frame = common.ANSI_ESCAPE.sub("", "\n".join(frames[-1]))
        self.assertTrue(last_frame.startswith("Menu"))
        self.assertIn("vLLM", last_frame.splitlines()[1])
        backend.close.assert_called_once_with()
        terminal.close.assert_called_once_with()

    def test_header_uses_graph_settings_and_hides_the_graph(self):
        common.display.graph_width = 12
        common.display.graph_height = 3

        def header_lines(visible):
            common.display.graph_visible = visible
            with mock.patch.dict(
                    common._gpu, {"temperatures": deque()}, clear=True), \
                    mock.patch.object(common, "ram", return_value=(50.0, 100.0)), \
                    mock.patch.object(common, "net", return_value=None), \
                    mock.patch.object(
                        common, "gpu", return_value=[80, 50, 100, 1000]
                    ), \
                    mock.patch.object(
                        common, "ollama_service_status", return_value=None
                    ), \
                    mock.patch.object(
                        common, "temperature_graph_rows",
                        return_value=(["x"], 60, 80),
                    ) as rows:
                lines = common.system_header("test")
            return lines, rows

        lines, rows = header_lines(True)
        self.assertEqual(rows.call_args.kwargs["width"], 12)
        self.assertEqual(rows.call_args.kwargs["height"], 3)
        self.assertTrue(any("GPU history" in line for line in lines))

        lines, rows = header_lines(False)
        rows.assert_not_called()
        self.assertFalse(any("GPU history" in line for line in lines))

    def test_monitor_preserves_display_settings_across_switches(self):
        common.display.graph_width = 52
        common.display.graph_height = 7
        common.display.graph_visible = False
        with mock.patch.object(main, "make_backend"), \
                mock.patch.object(
                    main, "run",
                    side_effect=[main.SwitchRequest("ollama"), 0],
                ), \
                mock.patch.object(main, "switch_backend", return_value=0), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()):
            result = main.run_monitor("vllm", "http://vllm")
        self.assertEqual(result, 0)
        self.assertEqual(common.display.graph_width, 52)
        self.assertEqual(common.display.graph_height, 7)
        self.assertFalse(common.display.graph_visible)


class BackendDetectionTests(unittest.TestCase):
    def test_help_documents_examples_keys_and_environment(self):
        output = io.StringIO()
        with mock.patch.object(main.sys, "stdout", new=output), \
                self.assertRaises(SystemExit) as raised:
            main.main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        text = output.getvalue()
        self.assertIn("llm-top switch {ollama,vllm}", text)
        self.assertNotIn("Ctrl+O", text)
        self.assertNotIn("Ctrl+V", text)
        self.assertNotIn("Q / Ctrl+C", text)
        self.assertNotIn("Q=Quit", text)
        self.assertIn("Ctrl+C", text)
        self.assertIn("VLLM_API_KEY", text)

    def test_detects_only_vllm(self):
        with mock.patch.object(main, "vllm_reachable", return_value=True), \
                mock.patch.object(main, "ollama_reachable", return_value=False):
            self.assertEqual(main.detect_backend("http://127.0.0.1:8000"), "vllm")

    def test_detects_only_ollama(self):
        with mock.patch.object(main, "vllm_reachable", return_value=False), \
                mock.patch.object(main, "ollama_reachable", return_value=True):
            self.assertEqual(main.detect_backend("http://127.0.0.1:8000"), "ollama")

    def test_ambiguous_backends_require_explicit_choice(self):
        with mock.patch.object(main, "vllm_reachable", return_value=True), \
                mock.patch.object(main, "ollama_reachable", return_value=True):
            with self.assertRaises(RuntimeError):
                main.detect_backend("http://127.0.0.1:8000")


class EventSnapshotTests(unittest.TestCase):
    def test_reads_only_the_first_inflight_snapshot(self):
        snapshot = {
            "type": "inflight",
            "data": json.dumps({
                "operation": "snapshot",
                "requests": [{"id": "1", "model": "m"}],
            }),
        }
        upsert = {
            "type": "inflight",
            "data": json.dumps({
                "operation": "upsert",
                "request": {"id": "2", "model": "m"},
            }),
        }
        stream = io.BytesIO((
            "event:message\ndata:" + json.dumps({"type": "modelStatus"}) +
            "\n\nevent:message\ndata:" + json.dumps(snapshot) +
            "\n\nevent:message\ndata:" + json.dumps(upsert) + "\n\n"
        ).encode())

        requests = vllm._event_snapshot(stream)
        self.assertEqual(requests, [{"id": "1", "model": "m"}])

    def test_missing_snapshot_remains_unknown(self):
        stream = io.BytesIO(
            b"event:message\ndata:{\"type\":\"inflight\",\"data\":\"{}\"}\n\n"
        )
        self.assertIsNone(vllm._event_snapshot(stream))

    def test_client_extraction_keeps_only_safe_fields(self):
        request = {
            "model": "m",
            "remote_ip": "192.168.1.20",
            "req_path": "/v1/chat/completions",
            "req_headers": {
                "User-Agent": "test-client/1.0",
                "Authorization": "secret",
                "X-Session-Id": "private-session",
            },
        }
        clients = vllm.clients_from_requests([request, request, request])
        self.assertEqual(clients, {
            "m": [("192.168.1.20", "/v1/chat/completions", "test-client/1.0")]
        })
        self.assertNotIn("secret", repr(clients))
        self.assertNotIn("private-session", repr(clients))


class SwapMonitorTests(unittest.TestCase):
    def test_idle_and_loading_clear_previous_model(self):
        monitor = vllm.Monitor("http://127.0.0.1:8000")
        monitor.samples = {"old": 1}
        monitor.models = ["old"]
        monitor.fetch = mock.Mock(return_value='{"running":[]}')
        monitor.poll()
        self.assertFalse(monitor.samples)
        self.assertFalse(monitor.models)
        self.assertIn("Switch to vLLM", monitor.swap_status)
        monitor.fetch.return_value = ('{"running":[{"model":"new","state":"starting",'
                                      '"proxy":"http://127.0.0.1:18000"}]}')
        monitor.poll()
        self.assertEqual(monitor.models, ["new"])
        self.assertIn("starting", monitor.swap_status)

    def test_ready_uses_local_backend_metrics(self):
        monitor = vllm.Monitor("http://127.0.0.1:8000")
        monitor.usage = mock.Mock()
        monitor.refresh_metadata = mock.Mock()
        monitor.refresh_clients = mock.Mock()
        monitor.fetch = mock.Mock(side_effect=[
            '{"running":[{"model":"m","state":"ready","proxy":"http://127.0.0.1:18000"}]}',
            metric("vllm:num_requests_running", 1)])
        monitor.poll()
        self.assertEqual(monitor.upstream, "http://127.0.0.1:18000")
        self.assertEqual(monitor.access_url, "http://127.0.0.1:8000")
        self.assertTrue(monitor.samples)


class WorkerListTests(unittest.TestCase):
    def test_lists_each_worker_with_the_accessing_proxy(self):
        monitor = mock.Mock()
        monitor.models = ["m"]
        monitor.access_url = "http://127.0.0.1:8000"
        groups = [("m", "0"), ("m", "1")]

        lines = vllm.worker_lines(monitor, groups)
        self.assertEqual(lines[1], "Worker        Client")
        self.assertNotIn("Client/Proxy", "\n".join(lines))
        endpoint_rows = [
            line for line in lines if "http://127.0.0.1:8000/v1" in line
        ]
        self.assertEqual(len(endpoint_rows), 2)
        self.assertIn("configured proxy", "\n".join(lines))
        self.assertNotIn("18000", "\n".join(lines))
        self.assertGreaterEqual(
            len(lines[2]), max(len(line) for line in lines[3:-1])
        )

    def test_marks_an_unknown_client_as_not_exposed(self):
        monitor = mock.Mock()
        monitor.models = ["m"]
        monitor.access_url = None
        monitor.clients = None

        lines = vllm.worker_lines(monitor, [("m", "0")])
        self.assertIn("not exposed", "\n".join(lines))
        self.assertNotIn("http://127.0.0.1:18000", "\n".join(lines))

    def test_shows_observed_clients_without_inventing_engine_mapping(self):
        monitor = mock.Mock()
        monitor.models = ["m"]
        monitor.access_url = "http://127.0.0.1:8000"
        monitor.clients = {
            "m": [("192.168.1.20", "/v1/chat/completions", "test-client/1.0")]
        }

        lines = vllm.worker_lines(monitor, [("m", "0"), ("m", "1")])
        text = "\n".join(lines)
        self.assertIn("model clients (engine unknown)", text)
        self.assertIn("192.168.1.20", text)
        self.assertIn("test-client/1.0", text)
        self.assertNotIn("18000", text)

    def test_repeats_model_column_for_every_client_row(self):
        monitor = mock.Mock()
        monitor.models = ["m"]
        monitor.access_url = None
        monitor.clients = {
            "m": [
                ("192.168.1.20", "/v1/chat/completions", "client-a"),
                ("192.168.1.21", "/v1/chat/completions", "client-b"),
            ]
        }

        lines = vllm.worker_lines(monitor, [("m", "0")])
        prefix = f"{'m':<13} "
        rows = [line for line in lines[3:-1] if line.startswith(prefix)]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row.startswith(prefix) for row in rows))
        self.assertEqual(len(lines[2]), vllm.W)
        self.assertTrue(
            all(len(line) <= vllm.W for line in lines[1:-1])
        )

    def test_marks_a_successful_snapshot_without_clients(self):
        monitor = mock.Mock()
        monitor.models = ["m"]
        monitor.access_url = "http://127.0.0.1:8000"
        monitor.clients = {"m": []}

        lines = vllm.worker_lines(monitor, [("m", "0")])
        self.assertIn("no active clients", "\n".join(lines))


class ModelMenuTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.catalog = pathlib.Path(directory.name) / "config.yaml"
        self.catalog.write_text(json.dumps({"models": {key: {} for key in (
            "nemochonk-nano", "qwen4-35b-a3b", "qwen4-satellitedown",
            "qwen3.8-nvfp4", "qwen3-coder-next")}}))
        patch = mock.patch.object(main, "CATALOG", self.catalog)
        self.addCleanup(main.refresh_models)
        patch.start()
        self.addCleanup(patch.stop)
        main.refresh_models()

    def test_reopen_reads_new_profiles_and_removes_old_ones(self):
        self.catalog.write_text("models:\n  fresh: {name: New model}\n  other: {}")
        result = self.choose("vllm", ["\x1b[D", "\r", "\r", "\r"])
        self.assertEqual(result.model, "fresh")
        self.assertEqual(main.VLLM_MODELS, {"fresh": "New model", "other": "other"})

    def test_missing_or_invalid_catalog_leaves_back_available(self):
        self.catalog.unlink()
        for content in (None, "models: [", "models: []"):
            if content:
                self.catalog.write_text(content)
            main.refresh_models()
            self.assertTrue(main.catalog_error)
            self.assertEqual(main.MENUS["model_menu"], ((None, "Back"),))

    def choose(self, backend_name, keys):
        backend = mock.Mock()
        backend.name = backend_name
        backend.monitor.models = ["qwen4-satellitedown"] if backend_name == "vllm" else []
        with mock.patch.object(main, "TerminalInput"), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch.object(main.common, "write_frame"), \
                mock.patch.object(main, "stdout_isatty", return_value=False):
            return main.run(backend, interactive=True)

    def test_vllm_selection_includes_live_ram_and_next_load(self):
        with mock.patch.object(common, "ram", return_value=(87.1, 121.7)), \
                mock.patch("llm_top_kv.model_memory", return_value=(131072, 4, 43.49, 20.5)):
            lines = main.menu_lines("vllm", 0, model_menu=True,
                                    samples={("vllm:kv_cache_usage_perc", ()): 0.125})
        text = common.ANSI_ESCAPE.sub("", "\n".join(lines))
        self.assertIn("87.1 / 121.7 GiB", text)
        self.assertIn("12.5% used", text)
        self.assertIn("43.49     20.50", text)
        self.assertLessEqual(max(map(len, text.splitlines())), 80)

    def test_kv_menu_from_both_backends(self):
        for backend in ("ollama", "vllm"):
            with mock.patch("llm_top_kv_menu.CacheMenu") as menu:
                menu.return_value.handle.return_value = True
                keys = ["\x1b[D"] + ["\x1b[B"] * 3 + ["\r", "\x1b", "\x1b[B", "\r"]
                self.assertEqual(self.choose(backend, keys), 0)
                menu.return_value.handle.assert_called_once_with("escape", "\x1b")

    def test_from_ollama(self):
        result = self.choose(
            "ollama", ["\x1b[D", "\x1b[B", "\r", "\x1b[B", "\r", "\r"]
        )
        self.assertEqual((result.target, result.model), ("vllm", "qwen4-35b-a3b"))

    def test_from_vllm_with_escape_and_reopen(self):
        keys = ["\x1b[D", "\r", "\x1b", "\r", "\x1b[B", "\r", "\r"]
        result = self.choose("vllm", keys)
        self.assertEqual((result.target, result.model), ("vllm", "qwen3.8-nvfp4"))

    def test_force_switch_arguments(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(main.subprocess, "run") as run:
            run.return_value.returncode = 0
            main.main(["switch", "vllm", "--model", "qwen3-coder-next", "--force"])
            main.main(["--switch", "ollama", "--force"])
        self.assertEqual(run.call_args_list, [
            mock.call(["/switch/run_vllm", "qwen3-coder-next", "--force"], check=False),
            mock.call(["/switch/run_ollama", "--force"], check=False),
        ])

    def test_model_selection_passes_id_to_script(self):
        with mock.patch.object(main, "SWITCH_DIR", "/switch"), \
                mock.patch.object(main.os.path, "isfile", return_value=True), \
                mock.patch.object(main.os, "access", return_value=True), \
                mock.patch.object(main.subprocess, "run") as run:
            run.return_value.returncode = 0
            main.main(["switch", "vllm", "--model", "qwen3-coder-next"])
        run.assert_called_once_with(["/switch/run_vllm", "qwen3-coder-next"], check=False)


class PromptTests(unittest.TestCase):
    def test_request_uses_public_endpoint_and_key(self):
        monitor = vllm.Monitor("http://example.test/", api_key="test")
        monitor.upstream = "http://worker.test"
        with mock.patch.object(vllm.urllib.request, "urlopen") as post:
            chunks = []

            def stream():
                yield b'data: {"choices":[{"delta":{"content":"O"}}]}\n'
                self.assertEqual(chunks, ["O"])
                yield b'data: {"choices":[{"delta":{"content":"K"},"finish_reason":"stop"}]}\n'
                self.assertEqual(chunks, ["O", "K"])
                yield b'data: {"choices":[],"usage":{"completion_tokens":2}}\n'
                yield b'data: [DONE]\n'

            post.return_value.__enter__.return_value = stream()
            result = monitor.test_prompt("model", "Grüße", chunks.append)
            self.assertEqual(result, vllm.PromptResult("OK", 2, "stop"))
        request = post.call_args.args[0]
        self.assertEqual(request.full_url, "http://example.test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test")
        data = json.loads(request.data)
        self.assertTrue(data["stream"])
        self.assertTrue(data["stream_options"]["include_usage"])
        self.assertEqual(data["model"], "model")
        self.assertEqual(data["messages"], [{"role": "user", "content": "Grüße"}])

    def test_mistral_uses_reasoning_effort_without_chat_template_kwargs(self):
        monitor = vllm.Monitor("http://example.test")
        with mock.patch.object(vllm.urllib.request, "urlopen") as post:
            post.return_value.__enter__.return_value = io.BytesIO(
                b"data: [DONE]\n"
            )
            monitor.test_prompt("nemochonk-nano", "Grüße", lambda chunk: None)
        data = json.loads(post.call_args.args[0].data)
        self.assertEqual(data["reasoning_effort"], "low")
        self.assertNotIn("chat_template_kwargs", data)

    def test_vllm_menu_round_trip(self):
        backend = mock.Mock()
        backend.name = "vllm"
        backend.monitor = vllm.Monitor("http://example.test")
        backend.monitor.models = ["active"]
        def reply(model, prompt, on_text):
            on_text("5")
            on_text("6")
            return vllm.PromptResult("56", 10, "stop")

        backend.monitor.test_prompt = mock.Mock(side_effect=reply)
        keys = ["\x1b[D", "\x1b[B", "\x1b[B", "\r", "\x1b[B", "\x1b[B", "\r"]
        with mock.patch.object(main, "TerminalInput"), \
                mock.patch.object(main, "read_key", side_effect=keys), \
                mock.patch("builtins.input", side_effect=["7 mal 8?", ""]), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()) as out:
            self.assertEqual(main.run(backend, interactive=True), 0)
        backend.monitor.test_prompt.assert_called_once_with("active", "7 mal 8?", mock.ANY)
        self.assertIn("56", out.getvalue())
        self.assertIn("10 output tokens", out.getvalue())
        self.assertIn("t/s (end-to-end)", out.getvalue())

    def test_limit_with_no_visible_answer(self):
        monitor = vllm.Monitor("http://example.test")
        monitor.models = ["active"]
        data = {"choices": [{"delta": {"content": None}, "finish_reason": "length"}],
                "usage": {"completion_tokens": 2048}}
        with mock.patch.object(vllm.urllib.request, "urlopen") as post, \
                mock.patch("builtins.input", side_effect=["test", ""]), \
                mock.patch.object(main.time, "monotonic", side_effect=[10, 74]), \
                mock.patch.object(main.sys, "stdout", new=io.StringIO()) as out:
            post.return_value.__enter__.return_value = io.BytesIO(
                b"data: " + json.dumps(data).encode() + b"\n\ndata: [DONE]\n")
            main.prompt_dialog(monitor, mock.MagicMock(), True)
        self.assertIn("32.00 t/s", out.getvalue())
        self.assertIn("Token limit reached", out.getvalue())
        payload = json.loads(post.call_args.args[0].data)
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])

    def test_cancel_or_starting_skips_request(self):
        for state, entry in [("", " "), ("", KeyboardInterrupt()), ("starting", "")]:
            monitor = mock.Mock(models=["active"], swap_status=state)
            terminal = mock.MagicMock()
            with mock.patch("builtins.input", side_effect=[entry]), \
                    mock.patch.object(main.sys, "stdout", new=io.StringIO()):
                main.prompt_dialog(monitor, terminal, True)
            monitor.test_prompt.assert_not_called()
            terminal.__enter__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
