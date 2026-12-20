import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import capture

NSYS_CSV = (
    "Time (%),Total Time (ns),Instances,Avg (ns),Name\n"
    "50.0,1000000,2,500000,gemm_a\n"
    "25.0,500000,1,500000,gemm_b\n"
    "25.0,500000,4,125000,attn\n"
)
NCU_LONG = (
    "Kernel Name,Metric Name,Metric Value\n"
    "gemm_a,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,92.0\n"
    "gemm_a,sm__throughput.avg.pct_of_peak_sustained_elapsed,40.0\n"
    "attn,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,45.0\n"
    "attn,sm__throughput.avg.pct_of_peak_sustained_elapsed,88.0\n"
)
NCU_WIDE = (
    "Kernel Name,DRAM Throughput (%),SM Throughput (%)\n"
    "gemm_a,92.0,40.0\n"
)
TARGET = ["python3", "-m", "serve", "--once"]


def exploding_runner(argv, timeout=None):
    raise AssertionError("runner called during dry-run: %r" % (argv,))


def make_fake_runner(root):
    calls = []

    def runner(argv, timeout=None):
        calls.append(list(argv))
        if argv[0] == "nsys" and "stats" in argv:
            return mock.Mock(returncode=0,stdout=NSYS_CSV)
        elif argv[0] == "nsys":
            out = Path(argv[argv.index("-o") + 1])
            out.write_text("fake nsys-rep")
        elif argv[0] == "ncu" and "--section" in argv:
            out = Path(argv[argv.index("--log-file") + 1])
            out.write_text(NCU_LONG)
        elif argv[0] == "ncu":
            out = Path(argv[argv.index("--log-file") + 1])
            out.write_text(NCU_LONG)
        return mock.Mock(returncode=0)

    return runner, calls


class Classify(unittest.TestCase):
    def test_sol_table(self):
        self.assertEqual(capture.classify_sol(92, 40), "memory-bound")
        self.assertEqual(capture.classify_sol(40, 90), "compute-bound")
        self.assertEqual(capture.classify_sol(90, 88), "dual-bound")
        self.assertEqual(capture.classify_sol(20, 25), "latency-bound")
        self.assertEqual(capture.classify_sol(60, 55), "balanced")
        self.assertEqual(capture.classify_sol(None, None), "unknown")
        self.assertEqual(capture.classify_sol("92%", None), "memory-bound")
        self.assertEqual(capture.classify_sol("junk", 40), "latency-bound")


class Plans(unittest.TestCase):
    def test_nsys_plan_contract(self):
        plan = capture.build_nsys_plan(TARGET, "cap.nsys-rep", "cap.nsys.csv")
        self.assertEqual(plan["workload"],
                         {"prefills": 1, "decode_tokens": 32})
        self.assertEqual(plan["commands"][0][:2], ["nsys", "profile"])
        self.assertEqual(plan["commands"][0][-len(TARGET):], TARGET)
        self.assertIn("cuda_gpu_kern_sum", plan["commands"][1])

    def test_ncu_plan_targets_kernels(self):
        plan = capture.build_ncu_plan(TARGET, ["gemm_a", "attn"], "cap.ncu.csv")
        argv = plan["commands"][0]
        self.assertEqual(argv[0], "ncu")
        regex = argv[argv.index("--kernel-name") + 1]
        self.assertEqual(argv[argv.index("--launch-skip")+1],"5")
        self.assertEqual(argv[argv.index("--launch-count")+1],"3")
        self.assertIn("gemm_a", regex)
        self.assertIn("attn", regex)
        self.assertIn("dram_throughput", capture.SOL_METRICS)
        sectioned = capture.build_ncu_plan(TARGET, ["gemm_a"], "s.csv",
                                           section="SpeedOfLight")
        self.assertIn("SpeedOfLight", sectioned["commands"][0])

    def test_bad_target_rejected(self):
        with self.assertRaises(ValueError):
            capture.build_nsys_plan([], "r", "c")
        with self.assertRaises(ValueError):
            capture.run_capture(["ok", ""], execute=False)


class ParseNcu(unittest.TestCase):
    def test_long_and_wide(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            long_path = root / "long.csv"
            long_path.write_text(NCU_LONG)
            parsed = capture.parse_ncu_csv(long_path)
            self.assertEqual(parsed["gemm_a"]["dram_pct"], 92.0)
            self.assertEqual(parsed["attn"]["sm_pct"], 88.0)
            self.assertIsNone(parsed["gemm_a"]["occupancy_pct"])
            wide_path = root / "wide.csv"
            wide_path.write_text(NCU_WIDE)
            wide = capture.parse_ncu_csv(wide_path)
            self.assertEqual(wide["gemm_a"]["sm_pct"], 40.0)

    def test_empty_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.csv"
            path.write_text("Kernel Name,Metric Name,Metric Value\n")
            with self.assertRaises(ValueError):
                capture.parse_ncu_csv(path)


class RunCapture(unittest.TestCase):
    def test_dry_run_never_executes_or_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = capture.run_capture(TARGET, out_dir=tmp,
                                         runner=exploding_runner)
            self.assertFalse(result["executed"])
            self.assertEqual(result["workload"]["decode_tokens"], 32)
            self.assertEqual(result["stage1"]["top5"], [])
            self.assertEqual(result["plan"]["nsys"]["stage"], "nsys-top5")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_execute_end_to_end_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner, calls = make_fake_runner(root)
            result = capture.run_capture(TARGET, out_dir=tmp, execute=True,
                                         runner=runner)
            self.assertTrue(result["executed"])
            self.assertEqual(result["schema"], capture.SCHEMA)
            names = [row["name"] for row in result["stage1"]["top5"]]
            self.assertEqual(names, ["gemm_a", "attn", "gemm_b"])
            classes = {row["name"]: row["class"]
                       for row in result["stage2"]["kernels"]}
            self.assertEqual(classes, {"gemm_a": "memory-bound",
                                       "attn": "compute-bound"})
            self.assertEqual(result["stage2"]["dominant_class"],
                             "memory-bound")
            self.assertEqual(result["sectional"]["targets"], ["gemm_a","attn"])
            self.assertEqual(len(result["sectional"]["steps"]), 2)
            self.assertEqual([call[0] for call in calls],
                             ["nsys", "nsys", "ncu", "ncu", "ncu", "ncu"])
            text = json.dumps(result, sort_keys=True)
            self.assertNotIn(str(root), text)


class Main(unittest.TestCase):
    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = capture.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_delegated_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _err = self.run_main(
                ["profile", "--capture", "--out-dir", tmp, "--"] + TARGET)
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertFalse(payload["executed"])
            self.assertEqual(payload["workload"],
                             {"prefills": 1, "decode_tokens": 32})
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_execute_writes_new_diagnosis_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner, _calls = make_fake_runner(root)
            argv = ["--execute", "--out-dir", tmp, "--"] + TARGET
            with mock.patch.object(capture, "_default_runner", runner):
                code, out, _err = self.run_main(argv)
                self.assertEqual(code, 0)
                payload = json.loads(out)
                self.assertTrue(payload["executed"])
                self.assertEqual(payload["diagnosis_name"],
                                 "capture.diagnosis.json")
                saved = json.loads(
                    (root / "capture.diagnosis.json").read_text())
                self.assertEqual(saved["stage2"]["dominant_class"],
                                 "memory-bound")
                code2, _out2, err2 = self.run_main(argv)
                self.assertEqual(code2, 2)
                self.assertIn("error", err2)

    def test_missing_target_is_usage_error(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                capture.main(["--out-dir", "."])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
