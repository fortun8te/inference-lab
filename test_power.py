"""Fixture-only tests for power.py. No live GPU, PC, or power setting is touched."""
import io
import json
import signal
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import power


FIXTURE_SCRIPT = r'''
import json, sys
log_path = sys.argv[sys.argv.index("--log") + 1] if "--log" in sys.argv else None

def record(line):
    if log_path:
        with open(log_path, "a") as f:
            f.write(line + "\n")

if "--get" in sys.argv:
    record("get")
    print(json.dumps({"limit_w": 120}))
    raise SystemExit(0)
if "--set" in sys.argv:
    record("set " + sys.argv[sys.argv.index("--set") + 1])
    raise SystemExit(0)
if "--restore" in sys.argv:
    record("restore " + sys.argv[sys.argv.index("--restore") + 1])
    raise SystemExit(0)
if "--probe" in sys.argv:
    record("probe")
    print(json.dumps({"min_w": 10, "max_w": 150}))
    raise SystemExit(0)

payload = json.loads(sys.stdin.read() or "{}")
limit = payload.get("limit_w")
record("adapter %g" % limit)
if (payload.get("workload") or {}).get("fail_at") == limit:
    print("boom", file=sys.stderr)
    raise SystemExit(3)
base = {30: 50.0, 50: 75.0, 80: 95.0}.get(limit, 10.0)
print(json.dumps({
    "throughput_tok_s": base,
    "W_avg": limit * 0.9 if limit else None,
    "peak_temp_C": 60 + (limit or 0) // 10,
}))
'''


def write_fixture(directory):
    script = Path(directory) / "fixture_measure.py"
    script.write_text(FIXTURE_SCRIPT)
    log = Path(directory) / "calls.log"
    return script, log


def sweep_config(script, log, **overrides):
    py = sys.executable
    config = dict(
        adapter=[py, str(script), "--log", str(log)],
        machine="fixture",
        limits_w=[30, 50, 80],
        supported_limits_w={"min_w": 10, "max_w": 150},
        daily_limit_w=50,
        max_limit_w=80,
        get_limit=[py, str(script), "--log", str(log), "--get"],
        set_limit=[py, str(script), "--log", str(log), "--set", "{limit_w}"],
        restore_limit=[py, str(script), "--log", str(log),
                       "--restore", "{original_limit_w}"],
        timeout_s=10,
    )
    config.update(overrides)
    return config


def log_lines(log):
    return log.read_text().splitlines() if log.exists() else []


class Parsing(unittest.TestCase):
    def test_nvidia_smi_csv(self):
        sample = power.parse_nvidia_smi("85.5, 67, 92, 8192\n")
        self.assertEqual(sample["power_w"], 85.5)
        self.assertEqual(sample["temp_c"], 67.0)
        self.assertEqual(sample["util_pct"], 92.0)
        self.assertEqual(sample["mem_used_mib"], 8192.0)

    def test_nvidia_smi_na_and_multi_gpu(self):
        sample = power.parse_nvidia_smi("[N/A], 70, [N/A], [N/A]\n40, 65, 50, 4096\n")
        self.assertEqual(sample["power_w"], 40.0)
        self.assertEqual(sample["temp_c"], 70.0)
        self.assertEqual(sample["util_pct"], 50.0)
        empty = power.parse_nvidia_smi("")
        self.assertIsNone(empty["power_w"])

    def test_powermetrics_gpu_then_combined(self):
        text = "CPU power: 3000 mW\nGPU power: 12500 mW\nCombined power: 15500 mW\n"
        self.assertEqual(power.parse_powermetrics(text)["power_w"], 12.5)
        combined_only = "CPU power: 3000 mW\nCombined power: 15500 mW\n"
        self.assertEqual(power.parse_powermetrics(combined_only)["power_w"], 15.5)
        self.assertIsNone(power.parse_powermetrics(text)["temp_c"])
        with_temp = text + "GPU die temp: 58 C\n"
        self.assertEqual(power.parse_powermetrics(with_temp)["temp_c"], 58.0)

    def test_machine_aliases(self):
        self.assertEqual(power.normalize_machine("macOS"), "mac")
        self.assertEqual(power.normalize_machine("WSL"), "nvidia")
        self.assertEqual(power.normalize_machine("windows"), "nvidia")
        self.assertEqual(power.normalize_machine("fixture"), "fixture")
        self.assertEqual(power.normalize_machine(lambda: None), "fixture")
        with self.assertRaises(ValueError):
            power.normalize_machine("toaster")


class SamplePower(unittest.TestCase):
    def test_nvidia_runner_updates_at_exit(self):
        calls = []

        def runner(argv, timeout=None):
            calls.append(argv)
            return "100, 70, 90, 8192\n"

        with power.sample_power("windows", runner=runner, interval_s=0.01) as tele:
            self.assertEqual(tele["samples"], 0)
            time.sleep(0.05)
        self.assertGreaterEqual(tele["samples"], 1)
        self.assertEqual(tele["W_avg"], 100.0)
        self.assertEqual(tele["W_max"], 100.0)
        self.assertEqual(tele["peak_temp_C"], 70.0)
        self.assertEqual(tele["source"], "nvidia-smi")
        self.assertEqual(tele["machine"], "nvidia")
        self.assertTrue(calls and calls[0][0] == "nvidia-smi")
        self.assertTrue(any("power.draw" in part for part in calls[0]))

    def test_mac_runner_uses_bounded_powermetrics(self):
        seen = []

        def runner(argv, timeout=None):
            seen.append(argv)
            return "GPU power: 9000 mW\nCPU power: 2000 mW\n"

        with power.sample_power("mac", runner=runner, interval_s=0.01) as tele:
            time.sleep(0.05)
        self.assertEqual(tele["W_avg"], 9.0)
        self.assertEqual(tele["source"], "powermetrics")
        self.assertIn("-n", seen[0])
        self.assertEqual(seen[0][seen[0].index("-n") + 1], "1")

    def test_fixture_sampler_sequences(self):
        samples = iter([
            dict(power_w=40, temp_c=55),
            dict(power_w=60, temp_c=65),
            None,
        ])

        def sampler():
            return next(samples, None)

        with power.sample_power("fixture", sampler=sampler, interval_s=0.01) as tele:
            time.sleep(0.08)
        self.assertEqual(tele["samples"], 2)
        self.assertEqual(tele["W_max"], 60.0)
        self.assertEqual(tele["peak_temp_C"], 65.0)
        self.assertGreaterEqual(tele["W_avg"], 40.0)
        self.assertLessEqual(tele["W_avg"], 60.0)
        self.assertIsNotNone(tele["energy_J"])

    def test_callable_machine_is_fixture_sampler(self):
        with power.sample_power(lambda: dict(W=25, peak_temp_C=44),
                                interval_s=0.01) as tele:
            time.sleep(0.04)
        self.assertEqual(tele["W_avg"], 25.0)
        self.assertEqual(tele["peak_temp_C"], 44.0)

    def test_body_exception_still_updates_and_propagates(self):
        with self.assertRaises(RuntimeError):
            with power.sample_power(lambda: dict(power_w=33, temp_c=50),
                                    interval_s=0.01) as tele:
                time.sleep(0.04)
                raise RuntimeError("workload failed")
        self.assertEqual(tele["W_avg"], 33.0)
        self.assertEqual(tele["peak_temp_C"], 50.0)

    def test_sampler_failure_recorded_not_raised(self):
        def runner(argv, timeout=None):
            raise FileNotFoundError("nvidia-smi missing")

        with power.sample_power("linux", runner=runner, interval_s=0.01) as tele:
            time.sleep(0.04)
        self.assertEqual(tele["samples"], 0)
        self.assertIsNone(tele["W_avg"])
        self.assertTrue(any("nvidia-smi missing" in e for e in tele["errors"]))

    def test_invalid_interval_rejected(self):
        with self.assertRaises(ValueError):
            power.sample_power("fixture", sampler=lambda: None, interval_s=0)


class LimitsAndFrontier(unittest.TestCase):
    def test_validate_limits_range_and_discrete(self):
        rng = {"min_w": 10, "max_w": 100}
        self.assertEqual(power.validate_limits([80, 30], rng), [30.0, 80.0])
        with self.assertRaises(ValueError):
            power.validate_limits([101], rng)
        with self.assertRaises(ValueError):
            power.validate_limits([9], rng)
        discrete = [30, 50, 80]
        self.assertEqual(power.validate_limits([50], discrete), [50.0])
        with self.assertRaises(ValueError):
            power.validate_limits([40], discrete)

    def test_validate_limits_structure(self):
        for bad in ([], [0], [-5], [float("nan")], [float("inf")], [30, 30], [True], "30"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                power.validate_limits(bad, {"min_w": 1, "max_w": 500})
        with self.assertRaises(ValueError):
            power.validate_limit(30, None)

    def test_supported_from_config_forms(self):
        self.assertEqual(power.parse_supported_limits(
            {"supported_limits_w": {"min_w": 5, "max_w": 90}}), ("range", 5.0, 90.0))
        self.assertEqual(power.parse_supported_limits(
            {"min_limit_w": 5, "max_limit_w": 90}), ("range", 5.0, 90.0))
        self.assertEqual(power.parse_supported_limits([30, 50]),
                         ("allowed", frozenset({30.0, 50.0})))
        self.assertIsNone(power.parse_supported_limits({"limits_w": [30]}))

    def test_pareto_frontier_drops_dominated(self):
        rows = [
            dict(limit_w=30, W_avg=28, throughput_tok_s=50),
            dict(limit_w=50, W_avg=60, throughput_tok_s=70),   # dominated by 80 row? no: cheaper
            dict(limit_w=80, W_avg=45, throughput_tok_s=90),   # dominates the 50 row
            dict(limit_w=100, W_avg=95, throughput_tok_s=95),
            dict(limit_w=30, W_avg=28, throughput_tok_s=50),   # duplicate
            dict(limit_w=10, throughput_tok_s=10),             # no watts: skipped
        ]
        frontier = power.pareto_frontier(rows)
        self.assertEqual([r["limit_w"] for r in frontier], [30, 80, 100])
        self.assertAlmostEqual(frontier[0]["perf_per_watt"], 50 / 28)

    def test_daily_vs_max(self):
        rows = [
            dict(limit_w=30, W_avg=28, throughput_tok_s=50),
            dict(limit_w=50, W_avg=48, throughput_tok_s=75),
            dict(limit_w=80, W_avg=75, throughput_tok_s=90),
        ]
        result = power.compare_daily_vs_max(rows, 50, 80)
        self.assertEqual(result["daily"]["limit_w"], 50.0)
        self.assertEqual(result["max"]["limit_w"], 80.0)
        self.assertAlmostEqual(result["throughput_retained_pct"], 100 * 75 / 90)
        self.assertAlmostEqual(result["throughput_loss_pct"], 100 - 100 * 75 / 90)
        self.assertAlmostEqual(result["power_saved_pct"], 100 * (75 - 48) / 75)
        self.assertLess(power.compare_daily_vs_max(rows)["daily"]["limit_w"], 80)

    def test_svg_plot(self):
        rows = [
            dict(limit_w=30, W_avg=28, throughput_tok_s=50),
            dict(limit_w=80, W_avg=75, throughput_tok_s=90),
        ]
        svg = power.render_svg_plot(rows)
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("30 W cap", svg)
        self.assertIn("#b00020", svg)
        self.assertIn("<polyline", svg)
        with self.assertRaises(ValueError):
            power.render_svg_plot([])


class GuardRestore(unittest.TestCase):
    def test_restore_on_exit_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            py = sys.executable
            guard = power.PowerLimitGuard(
                set_limit=[py, str(script), "--log", str(log), "--set", "{limit_w}"],
                get_limit=[py, str(script), "--log", str(log), "--get"],
                restore_limit=[py, str(script), "--log", str(log),
                               "--restore", "{original_limit_w}"],
                supported={"min_w": 10, "max_w": 150})
            with guard:
                guard.apply(50)
            self.assertFalse(guard.restore())
            self.assertEqual(log_lines(log), ["get", "set 50", "restore 120"])
            self.assertEqual(guard.original_limit_w, 120.0)

    def test_restore_on_signal(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            py = sys.executable
            guard = power.PowerLimitGuard(
                set_limit=[py, str(script), "--log", str(log), "--set", "{limit_w}"],
                get_limit=[py, str(script), "--log", str(log), "--get"],
                restore_limit=[py, str(script), "--log", str(log),
                               "--restore", "{original_limit_w}"],
                supported={"min_w": 10, "max_w": 150})
            guard.__enter__()
            try:
                guard.apply(30)
                with self.assertRaises(SystemExit) as caught:
                    guard.handle_signal(signal.SIGTERM, None)
                self.assertEqual(caught.exception.code, 128 + signal.SIGTERM)
            finally:
                guard.__exit__(None, None, None)
            self.assertEqual(log_lines(log), ["get", "set 30", "restore 120"])

    def test_apply_rejects_unsupported_without_calling_set(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            py = sys.executable
            guard = power.PowerLimitGuard(
                set_limit=[py, str(script), "--log", str(log), "--set", "{limit_w}"],
                supported={"min_w": 10, "max_w": 100})
            with self.assertRaises(ValueError):
                guard.apply(500)
            self.assertEqual(log_lines(log), [])


class Sweep(unittest.TestCase):
    def test_plan_never_runs_anything(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            result = power.run_sweep(sweep_config(script, log))
            self.assertFalse(result["executed"])
            self.assertEqual([r["status"] for r in result["rows"]], ["planned"] * 3)
            self.assertEqual(result["pareto_frontier"], [])
            self.assertEqual(log_lines(log), [])

    def test_plan_rejects_unsupported_static_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            config = sweep_config(script, log, limits_w=[30, 500])
            with self.assertRaises(ValueError):
                power.run_sweep(config)
            self.assertEqual(log_lines(log), [])

    def test_execute_fixture_adapter_and_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)

            result = power.run_sweep(
                sweep_config(script, log), execute=True,
                sampler=lambda: dict(power_w=55, temp_c=61), interval_s=0.01)
            self.assertTrue(result["executed"])
            self.assertEqual([r["limit_w"] for r in result["rows"]], [30.0, 50.0, 80.0])
            self.assertEqual([r["throughput_tok_s"] for r in result["rows"]],
                             [50.0, 75.0, 95.0])
            for row in result["rows"]:
                self.assertAlmostEqual(row["W_avg"], 55.0)
                self.assertEqual(row["peak_temp_C"], 61.0)
            self.assertTrue(result["restored"])
            self.assertEqual(log_lines(log), [
                "get", "set 30", "adapter 30",
                "set 50", "adapter 50",
                "set 80", "adapter 80",
                "restore 120",
            ])
            self.assertEqual(result["daily_vs_max"]["daily"]["limit_w"], 50.0)
            self.assertEqual(result["daily_vs_max"]["max"]["limit_w"], 80.0)

    def test_execute_restores_when_adapter_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            config = sweep_config(script, log, workload={"fail_at": 50})
            with self.assertRaises(RuntimeError):
                power.run_sweep(config, execute=True, interval_s=0.01)
            self.assertEqual(log_lines(log), [
                "get", "set 30", "adapter 30",
                "set 50", "adapter 50",
                "restore 120",
            ])

    def test_execute_requires_supported_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            config = sweep_config(script, log)
            del config["supported_limits_w"]
            with self.assertRaises(ValueError):
                power.run_sweep(config, execute=True)
            self.assertEqual(log_lines(log), [])

    def test_execute_rejects_unsupported_before_any_call(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            config = sweep_config(script, log, limits_w=[30, 500],
                                  max_limit_w=None, daily_limit_w=None)
            with self.assertRaises(ValueError):
                power.run_sweep(config, execute=True)
            self.assertEqual(log_lines(log), [])

    def test_execute_probe_supplies_supported_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            py = sys.executable
            config = sweep_config(script, log,
                                  probe_limits=[py, str(script), "--log", str(log),
                                                "--probe"])
            del config["supported_limits_w"]
            result = power.run_sweep(config, execute=True, interval_s=0.01)
            self.assertTrue(result["probe_used"])
            self.assertEqual(result["supported_limits"]["max_w"], 150.0)
            self.assertEqual(log_lines(log)[0], "probe")

    def test_fixture_results_frontier_without_execute(self):
        config = dict(
            machine="fixture", limits_w=[30, 50, 80],
            supported_limits_w={"min_w": 10, "max_w": 150},
            daily_limit_w=50, max_limit_w=80,
            results=[
                dict(limit_w=30, W_avg=28, throughput_tok_s=50, peak_temp_C=55),
                dict(limit_w=50, W_avg=48, throughput_tok_s=75, peak_temp_C=60),
                dict(limit_w=80, W_avg=75, throughput_tok_s=90, peak_temp_C=70),
            ])
        result = power.run_sweep(config)
        self.assertFalse(result["executed"])
        self.assertEqual(result["pareto_limits_w"], [30.0, 50.0, 80.0])
        svg = power.render_svg_plot(result["rows"], frontier=result["pareto_frontier"])
        self.assertIn("50 W cap", svg)

    def test_fixture_results_must_match_limits(self):
        config = dict(limits_w=[30], results=[dict(limit_w=99, throughput_tok_s=1)])
        with self.assertRaises(ValueError):
            power.run_sweep(config)


class Cli(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = power.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_plan_with_fixture_results_plot_and_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config_path = root / "sweep.json"
            config_path.write_text(json.dumps(dict(
                machine="fixture", limits_w=[30, 80],
                supported_limits_w={"min_w": 10, "max_w": 150},
                daily_limit_w=30, max_limit_w=80,
                results=[
                    dict(limit_w=30, W_avg=28, throughput_tok_s=50),
                    dict(limit_w=80, W_avg=75, throughput_tok_s=90),
                ])))
            plot = root / "frontier.svg"
            receipt = root / "receipt.json"
            code, out, err = self.run_cli(
                ["sweep", str(config_path), "--output", str(receipt),
                 "--plot", str(plot)])
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertFalse(payload["executed"])
            self.assertEqual(payload["pareto_limits_w"], [30.0, 80.0])
            self.assertEqual(payload["plot_name"], "frontier.svg")
            self.assertTrue(receipt.exists())
            self.assertTrue(plot.exists())
            self.assertIn("<svg", plot.read_text())
            self.assertNotIn(str(root), receipt.read_text())

    def test_cli_execute_fixture_adapter(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            config_path = Path(temp) / "sweep.json"
            config_path.write_text(json.dumps(sweep_config(script, log)))
            code, out, err = self.run_cli(
                ["sweep", str(config_path), "--execute", "--interval-s", "0.01"])
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["executed"])
            self.assertEqual(len(payload["rows"]), 3)
            self.assertEqual(payload["rows"][0]["W_avg"], 27.0)
            self.assertEqual(log_lines(log)[-1], "restore 120")

    def test_cli_execute_without_supported_returns_2(self):
        with tempfile.TemporaryDirectory() as temp:
            script, log = write_fixture(temp)
            config = sweep_config(script, log)
            del config["supported_limits_w"]
            config_path = Path(temp) / "sweep.json"
            config_path.write_text(json.dumps(config))
            code, out, err = self.run_cli(["sweep", str(config_path), "--execute"])
            self.assertEqual(code, 2)
            self.assertIn("error:", err)
            self.assertEqual(log_lines(log), [])

    def test_cli_missing_config_returns_2(self):
        code, out, err = self.run_cli(["sweep", "/nonexistent/sweep.json"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()



class FrontierV2(unittest.TestCase):
    def test_latency_can_keep_a_slower_point(self):
        rows=[dict(W_avg=50,throughput_tok_s=100,TTFT_ms=800),
              dict(W_avg=60,throughput_tok_s=90,TTFT_ms=100),
              dict(W_avg=60,throughput_tok_s=70,TTFT_ms=300)]
        self.assertEqual(len(power.pareto_frontier(rows)),2)
