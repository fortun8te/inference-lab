import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import profiler

HERE = Path(__file__).resolve().parent
PROFILER = HERE / "profiler.py"

NSYS_CSV = (
    "Time (%),Total Time (ns),Instances,Avg (ns),Name\n"
    "50.0,1000000,2,500000,gemm_a\n"
    "25.0,500000,1,500000,gemm_b\n"
    "25.0,500000,4,125000,attn\n"
)
METAL_CSV = (
    "Kernel,GPU Duration (us),Bytes\n"
    "fusion,100.0,2000000000\n"
    "fusion,100.0,2000000000\n"
    "copy,50.0,500000000\n"
)


class TraceFixture:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.root / name
        path.write_text(text)
        return path

class Traces(TraceFixture, unittest.TestCase):
    def test_nsys_summary_csv(self):
        path = self.write("nsys.csv", NSYS_CSV)
        kernels = profiler.parse_trace(path)
        self.assertEqual([k["name"] for k in kernels],
                         ["gemm_a", "attn", "gemm_b"])
        self.assertEqual(kernels[1]["count"], 4)
        summary = profiler.summarize_trace(path)
        self.assertEqual(summary["total_ns"], 2_000_000.0)
        self.assertEqual(summary["total_ms"], 2.0)
        self.assertEqual(summary["event_count"], 7)
        self.assertEqual(summary["kernel_count"], 3)
        self.assertEqual(summary["source_format"], "csv")
        self.assertIsNone(summary["duration_unit_assumed"])
        self.assertIsNone(summary["bandwidth_gb_s"])
        self.assertEqual(summary["top5"][0]["name"], "gemm_a")
        self.assertAlmostEqual(summary["top5"][0]["share_pct"], 50.0)
        self.assertAlmostEqual(
            sum(r["share_pct"] for r in summary["top5"]), 100.0)

    def test_metal_per_launch_csv_and_bandwidth(self):
        path = self.write("metal.csv", METAL_CSV)
        summary = profiler.summarize_trace(path)
        self.assertEqual(summary["kernel_count"], 2)
        self.assertEqual(summary["event_count"], 3)
        top = summary["top"][0]
        self.assertEqual(top["name"], "fusion")
        self.assertEqual(top["total_us"], 200.0)
        self.assertEqual(top["count"], 2)
        self.assertEqual(top["bandwidth_gb_s"], 20_000.0)
        self.assertEqual(summary["bytes_moved"], 4_500_000_000)
        self.assertEqual(summary["bandwidth_gb_s"], 18_000.0)

    def test_bytes_override(self):
        path = self.write("metal.csv", METAL_CSV)
        summary = profiler.summarize_trace(path, bytes_moved=250_000)
        self.assertEqual(summary["bytes_moved"], 250_000)
        self.assertEqual(summary["bandwidth_gb_s"], 1.0)
        self.assertEqual(summary["top"][0]["bandwidth_gb_s"], 20_000.0)

    def test_value_suffix_and_no_unit_defaults(self):
        suffixed = self.write("sfx.csv", "Name,Duration\nk,1.5 ms\n")
        self.assertEqual(profiler.parse_trace(suffixed)[0]["total_ns"],
                         1_500_000.0)
        plain = self.write("plain.csv", "Name,Duration\nk,250\n")
        summary = profiler.summarize_trace(plain)
        self.assertEqual(summary["total_ns"], 250_000.0)
        self.assertEqual(summary["duration_unit_assumed"], "us")
        summ = self.write("summ.csv",
                          "Total Time,Instances,Name\n1000,2,k\n")
        summary = profiler.summarize_trace(summ)
        self.assertEqual(summary["total_ns"], 1000.0)
        self.assertEqual(summary["duration_unit_assumed"], "ns")

    def test_chrome_trace_json(self):
        path = self.write("chrome.json", json.dumps({"traceEvents": [
            {"name": "k1", "ph": "X", "dur": 100.0},
            {"name": "k1", "ph": "X", "dur": 100.0},
            {"name": "meta", "ph": "i", "args": {}},
            {"name": "k2", "ph": "X", "dur": 50.0},
        ]}))
        kernels = profiler.parse_trace(path)
        self.assertEqual([(k["name"], k["count"]) for k in kernels],
                         [("k1", 2), ("k2", 1)])
        self.assertEqual(kernels[0]["total_ns"], 200_000.0)

    def test_json_list_and_kernels_object(self):
        listed = self.write("list.json", json.dumps([
            {"name": "a", "duration_ns": 10000, "count": 2, "bytes": 3000},
            {"name": "b", "duration_us": 2.0},
        ]))
        summary = profiler.summarize_trace(listed)
        self.assertEqual(summary["event_count"], 3)
        self.assertEqual(summary["top"][0]["name"], "a")
        self.assertIsNone(summary["bandwidth_gb_s"])
        obj = self.write("obj.json", json.dumps({"kernels": [
            {"name": "a", "total_ns": 1_000_000_000, "count": 1,
             "bytes": 2_000_000_000}]}))
        summary = profiler.summarize_trace(obj)
        self.assertEqual(summary["bandwidth_gb_s"], 2.0)
        self.assertEqual(summary["top"][0]["bandwidth_gb_s"], 2.0)

    def test_extensionless_sniffing_and_tsv(self):
        path = self.write("trace", '[{"name":"a","duration_ns":5}]')
        self.assertEqual(profiler.parse_trace(path)[0]["total_ns"], 5.0)
        tsv = self.write("t.tsv", "Name\tDuration (us)\nk\t3\n")
        self.assertEqual(profiler.parse_trace(tsv)[0]["total_ns"], 3000.0)

    def test_bad_traces_fail_closed(self):
        with self.assertRaises(ValueError):
            profiler.parse_trace(self.write("empty.csv", "Name,Duration\n"))
        with self.assertRaises(ValueError):
            profiler.parse_trace(self.write("nocol.csv", "Foo,Bar\n1,2\n"))
        with self.assertRaises(ValueError):
            profiler.parse_trace(
                self.write("neg.csv", "Name,Duration (ns)\nk,-5\n"))
        with self.assertRaises(ValueError):
            profiler.parse_trace(self.write("bad.json", "{not json"))
        with self.assertRaises(ValueError):
            profiler.parse_trace(self.write(
                "nodur.json", json.dumps([{"name": "k"}])))
        with self.assertRaises(OSError):
            profiler.parse_trace(self.root / "missing.csv")

    def test_top_ties_are_deterministic(self):
        kernels = [dict(name=n, total_ns=100.0, count=1, bytes_moved=None)
                   for n in ("zeta", "alpha", "mid")]
        self.assertEqual([r["name"] for r in profiler.top_kernels(kernels, 2)],
                         ["alpha", "mid"])
        with self.assertRaises(ValueError):
            profiler.top_kernels(kernels, 0)

    def test_bandwidth_helper(self):
        self.assertEqual(profiler.effective_bandwidth_gb_s(2_000_000_000,
                                                           1_000_000_000), 2.0)
        self.assertIsNone(profiler.effective_bandwidth_gb_s(None, 10))
        self.assertIsNone(profiler.effective_bandwidth_gb_s(10, 0))
        with self.assertRaises(ValueError):
            profiler.effective_bandwidth_gb_s(-1, 10)

    def test_summary_has_no_absolute_path(self):
        path = self.write("nsys.csv", NSYS_CSV)
        text = json.dumps(profiler.summarize_trace(path))
        self.assertNotIn(str(path), text)
        self.assertNotIn(str(self.root), text)
        self.assertEqual(json.loads(text)["trace_name"], "nsys.csv")


class Parity(unittest.TestCase):
    def test_exact_tokens(self):
        result = profiler.parity_check([1, 2, 3], [1, 2, 3])
        self.assertTrue(result["passed"])
        self.assertTrue(result["exact_match"])
        result = profiler.parity_check([1, 2, 3], [1, 9, 3])
        self.assertFalse(result["passed"])
        self.assertEqual(result["mismatches"], 1)
        self.assertAlmostEqual(result["max_abs_diff"], 7.0)

    def test_float_tolerance_boundary(self):
        ok = profiler.parity_check([100.0], [100.05], atol=0.0, rtol=0.0005)
        self.assertTrue(ok["passed"])
        bad = profiler.parity_check([100.0], [100.06], atol=0.0, rtol=0.0005)
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["mean_abs_diff"], 0.06)

    def test_shapes_and_special_values(self):
        nested = profiler.parity_check([[1.0, 2.0], [3.0]], [1.0, 2.0, 3.0])
        self.assertTrue(nested["passed"])
        wrapped = profiler.parity_check({"tokens": [7]}, {"values": [7]})
        self.assertTrue(wrapped["passed"])
        short = profiler.parity_check([1, 2], [1])
        self.assertFalse(short["passed"])
        self.assertEqual(short["length_expected"], 2)
        nan = profiler.parity_check([1.0], [float("nan")])
        self.assertFalse(nan["passed"])
        self.assertEqual(nan["nonfinite"], 1)
        words = profiler.parity_check(["a", "b"], ["a", "b"])
        self.assertTrue(words["passed"])
        self.assertIsNone(words["max_abs_diff"])
        empty = profiler.parity_check([], [])
        self.assertTrue(empty["passed"] is False)
        self.assertEqual(empty["checked"], 0)
        with self.assertRaises(ValueError):
            profiler.parity_check([1], [1], atol=-1)


class Gates(unittest.TestCase):
    def good_parity(self):
        return profiler.parity_check([1, 2], [1, 2])

    def test_candidate(self):
        gate = profiler.paired_gate([100, 100, 100, 100],
                                    [80, 80, 80, 80], self.good_parity())
        self.assertEqual(gate["verdict"], "candidate")
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["paired_gain_pct"], [25.0] * 4)
        self.assertAlmostEqual(gate["median_gain_pct"], 25.0)
        self.assertAlmostEqual(gate["drift_pct"], 0.0)

    def test_parity_fail_beats_speed(self):
        bad = profiler.parity_check([1], [2])
        gate = profiler.paired_gate([100, 100, 100], [50, 50, 50], bad)
        self.assertEqual(gate["verdict"], "parity-fail")
        self.assertFalse(gate["passed"])

    def test_missing_parity_caps_at_screen_only(self):
        gate = profiler.paired_gate([100, 100, 100], [50, 50, 50])
        self.assertEqual(gate["verdict"], "screen-only")
        self.assertEqual(gate["parity"], "missing")

    def test_noisy_and_weak_gain(self):
        gate = profiler.paired_gate([100, 100, 100], [80, 80, 200],
                                    self.good_parity())
        self.assertEqual(gate["verdict"], "noisy")
        gate = profiler.paired_gate([100, 100, 100], [99, 99, 99],
                                    self.good_parity())
        self.assertEqual(gate["verdict"], "screen-only")
        self.assertLess(gate["worst_gain_pct"], 5.0)

    def test_incomplete_and_invalid(self):
        gate = profiler.paired_gate([100, 100], [80, 80], self.good_parity())
        self.assertEqual(gate["verdict"], "incomplete")
        gate = profiler.paired_gate([100, 100, 100], [80, 80],
                                    self.good_parity())
        self.assertEqual(gate["verdict"], "incomplete")
        for bad_times in ([100, 0, 100], [100, -5, 100],
                          [100, float("inf"), 100]):
            gate = profiler.paired_gate(bad_times, [80, 80, 80],
                                        self.good_parity())
            self.assertEqual(gate["verdict"], "invalid")
        with self.assertRaises(ValueError):
            profiler.paired_gate([100], [80], min_pairs=0)

    def test_verify_pair_never_certifies(self):
        base = {"total_ns": 1000.0}
        cand = {"total_ns": 500.0}
        gate = profiler.verify_pair(base, cand, self.good_parity())
        self.assertEqual(gate["verdict"], "screen-only")
        self.assertFalse(gate["passed"])
        self.assertAlmostEqual(gate["gain_pct"], 100.0)
        slow = profiler.verify_pair(base, {"total_ns": 2000.0},
                                    self.good_parity())
        self.assertEqual(slow["verdict"], "no-gain")
        bad = profiler.verify_pair(base, cand,
                                   profiler.parity_check([1], [2]))
        self.assertEqual(bad["verdict"], "parity-fail")


class VerifyTraces(TraceFixture, unittest.TestCase):
    def chrome(self, name, rows):
        return self.write(name, json.dumps({"traceEvents": [
            {"name": n, "ph": "X", "dur": d} for n, d in rows]}))

    def test_paired_events_certify_candidate(self):
        base = self.chrome("b.json", [("k", 100.0)] * 4)
        cand = self.chrome("c.json", [("k", 80.0)] * 4)
        parity = profiler.parity_check([1, 2], [1, 2])
        receipt = profiler.verify_traces(base, cand, parity, now=42)
        self.assertEqual(receipt["verdict"], "candidate")
        self.assertEqual(receipt["gate"]["basis"] if "basis" in receipt["gate"]
                         else "paired", "paired")
        self.assertEqual(receipt["at"], 42.0)
        self.assertEqual(receipt["baseline"]["trace_name"], "b.json")
        self.assertEqual(len(receipt["baseline"]["trace_sha256"]), 64)

    def test_mismatched_names_fall_back_to_totals(self):
        base = self.chrome("b.json", [("a", 100.0), ("b", 100.0),
                                      ("c", 100.0), ("d", 100.0)])
        cand = self.chrome("c.json", [("a", 80.0), ("b", 80.0)])
        parity = profiler.parity_check([1], [1])
        receipt = profiler.verify_traces(base, cand, parity)
        self.assertEqual(receipt["gate"]["basis"], "totals")
        self.assertEqual(receipt["verdict"], "screen-only")

    def test_kernel_selection_pairs_one_kernel(self):
        base = self.chrome("b.json", [("slow", 1000.0), ("k", 100.0),
                                      ("k", 100.0), ("k", 100.0)])
        cand = self.chrome("c.json", [("slow", 1000.0), ("k", 80.0),
                                      ("k", 80.0), ("k", 80.0)])
        parity = profiler.parity_check([1], [1])
        receipt = profiler.verify_traces(base, cand, parity, kernel="k")
        self.assertEqual(receipt["verdict"], "candidate")


class Receipts(TraceFixture, unittest.TestCase):
    def pair_files(self):
        base = self.write("b.json", json.dumps(
            {"traceEvents": [{"name": "k", "ph": "X", "dur": 100.0}] * 4}))
        cand = self.write("c.json", json.dumps(
            {"traceEvents": [{"name": "k", "ph": "X", "dur": 80.0}] * 4}))
        return base, cand

    def test_save_load_roundtrip_and_refuse_overwrite(self):
        base, cand = self.pair_files()
        parity = profiler.parity_check([1], [1])
        target = self.root / "receipt.json"
        receipt = profiler.record_iteration(base, cand, target,
                                            parity=parity, now=7)
        self.assertEqual(receipt["verdict"], "candidate")
        loaded = profiler.load_receipt(target)
        self.assertEqual(loaded["verdict"], "candidate")
        self.assertEqual(loaded["schema"], profiler.SCHEMA)
        with self.assertRaises(ValueError):
            profiler.save_receipt(target, receipt)
        text = target.read_text()
        self.assertNotIn(str(self.root), text)
        self.assertNotIn(str(base), text)

    def test_load_rejects_foreign_json(self):
        path = self.write("foreign.json", '{"hello": 1}')
        with self.assertRaises(ValueError):
            profiler.load_receipt(path)
        with self.assertRaises(ValueError):
            profiler.save_receipt(self.root / "x.json", {"schema": "nope"})


class Cli(TraceFixture, unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(PROFILER), *args],
                              capture_output=True, text=True, timeout=60)

    def test_single_trace_json_and_human(self):
        path = self.write("nsys.csv", NSYS_CSV)
        proc = self.run_cli(str(path), "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["total_ms"], 2.0)
        self.assertEqual(len(payload["top5"]), 3)
        proc = self.run_cli(str(path))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("gemm_a", proc.stdout)
        self.assertIn("2.000 ms", proc.stdout)

    def test_pair_candidate_and_parity_fail_exit_codes(self):
        base = self.write("b.json", json.dumps(
            {"traceEvents": [{"name": "k", "ph": "X", "dur": 100.0}] * 4}))
        cand = self.write("c.json", json.dumps(
            {"traceEvents": [{"name": "k", "ph": "X", "dur": 80.0}] * 4}))
        vb = self.write("vb.json", "[1, 2, 3]")
        vc = self.write("vc.json", "[1, 2, 3]")
        proc = self.run_cli(str(base), str(cand), "--json",
                            "--baseline-values", str(vb),
                            "--candidate-values", str(vc))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["verdict"], "candidate")
        bad = self.write("vc2.json", "[9, 9, 9]")
        proc = self.run_cli(str(base), str(cand), "--json",
                            "--baseline-values", str(vb),
                            "--candidate-values", str(bad))
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["verdict"], "parity-fail")

    def test_pair_receipt_file(self):
        base = self.write("b.json", json.dumps(
            {"traceEvents": [{"name": "k", "ph": "X", "dur": 100.0}] * 4}))
        cand = self.write("c.json", json.dumps(
            {"traceEvents": [{"name": "k", "ph": "X", "dur": 80.0}] * 4}))
        vb = self.write("vb.json", "[1]")
        vc = self.write("vc.json", "[1]")
        receipt = self.root / "r.json"
        args = (str(base), str(cand), "--receipt", str(receipt),
                "--baseline-values", str(vb), "--candidate-values", str(vc))
        proc = self.run_cli(*args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(profiler.load_receipt(receipt)["verdict"], "candidate")
        proc = self.run_cli(*args)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("already exists", proc.stderr)

    def test_errors_exit_2(self):
        proc = self.run_cli(str(self.root / "missing.csv"), "--json")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("error", json.loads(proc.stderr))
        bad = self.write("bad.csv", "Foo,Bar\n1,2\n")
        proc = self.run_cli(str(bad))
        self.assertEqual(proc.returncode, 2)
        self.assertTrue(proc.stderr.startswith("error:"))


class Safety(unittest.TestCase):
    def test_profiler_has_no_execution_or_private_paths(self):
        source = PROFILER.read_text()
        for forbidden in ("subprocess", "pickle", "eval(", "exec(",
                          "__import__", "os.system", "socket", "urllib",
                          "/Users/", "/home/"):
            self.assertNotIn(forbidden, source)
        self.assertNotIn("home()", source)

    def test_trace_content_is_data_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evil.json"
            path.write_text(json.dumps([{
                "name": "__import__('os').system('echo pwned')",
                "duration_ns": 10}]))
            kernels = profiler.parse_trace(path)
            self.assertEqual(kernels[0]["count"], 1)
            self.assertIn("__import__", kernels[0]["name"])


if __name__ == "__main__":
    unittest.main()
