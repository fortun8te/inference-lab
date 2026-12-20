import copy
import io
import json
import math
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import verifier

MODEL = "toy-model"
REVISION = "rev-abc123"
TOKENIZER = "toy-tokenizer@rev-9"
LOG_HALF = math.log(0.5)
LOG_QUARTER = math.log(0.25)

BY_PROMPT = {c["messages"][0]["content"]: c for c in verifier.CANARIES}


def correct_answer(canary):
    e = canary["expect"]
    if e["kind"] == "exact":
        return e["text"]
    if e["kind"] == "contains":
        return "\n".join(list(e["all"]) + [e["any"][0]])
    if e["kind"] == "json":
        return json.dumps(e["value"])
    if e["kind"] == "tool":
        return json.dumps({"tool": e["tool"], "arguments": e["arguments"]})
    raise AssertionError(e["kind"])


def canned_response(body, mode="correct"):
    """Build a fake OpenAI response for a request body. Modes: correct,
    wrong (bad answers, same distribution shape), divergent (good answers,
    shifted first-token distribution), no_logprobs, no_topk."""
    canary = BY_PROMPT[body["messages"][-1]["content"]]
    if mode == "wrong":
        text = "wrong"
    else:
        text = correct_answer(canary)
    first = text.split()[0] if text.split() else "wrong"
    if mode == "divergent":
        content = [{"token": "__divergent__", "logprob": math.log(0.9),
                    "top_logprobs": [{"token": "__divergent__", "logprob": math.log(0.9)},
                                     {"token": "__other__", "logprob": math.log(0.05)}]}]
    elif mode == "no_logprobs":
        content = None
    elif mode == "no_topk":
        content = [{"token": first, "logprob": LOG_HALF}]
    else:
        tok = "wrong" if mode == "wrong" else first
        content = [{"token": tok, "logprob": LOG_HALF,
                    "top_logprobs": [{"token": tok, "logprob": LOG_HALF},
                                     {"token": "__other__", "logprob": LOG_QUARTER}]}]
    choice = {"message": {"role": "assistant", "content": text}}
    if content is not None:
        choice["logprobs"] = {"content": content}
    return {"choices": [choice]}


def fake_send(mode="correct", captured=None, fail_prompt=None):
    def send(body):
        if captured is not None:
            captured.append(body)
        prompt = body["messages"][-1]["content"]
        if fail_prompt is not None and prompt == fail_prompt:
            raise OSError("simulated transport failure")
        return canned_response(body, mode)
    return send


def correct_results():
    return verifier.run_canaries(MODEL, fake_send("correct"))


def make_server(mode="correct"):
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured.append({"path": self.path, "body": body,
                             "content_type": self.headers.get("Content-Type")})
            payload = json.dumps(canned_response(body, mode)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, captured


class CanariesTest(unittest.TestCase):
    def test_fixed_32_with_category_counts(self):
        self.assertEqual(len(verifier.CANARIES), 32)
        ids = [c["id"] for c in verifier.CANARIES]
        self.assertEqual(len(set(ids)), 32)
        self.assertEqual(ids[0], "canary-01")
        self.assertEqual(ids[-1], "canary-32")
        counts = {}
        for c in verifier.CANARIES:
            counts[c["category"]] = counts.get(c["category"], 0) + 1
        self.assertEqual(counts, {"retrieval": 8, "code": 6, "tool": 6,
                                  "json": 4, "reasoning": 4, "instruction": 4})

    def test_required_kinds_present(self):
        kinds = {c["expect"]["kind"] for c in verifier.CANARIES}
        self.assertEqual(kinds, {"exact", "contains", "json", "tool"})
        cats = {c["category"] for c in verifier.CANARIES}
        self.assertIn("code", cats)
        self.assertIn("tool", cats)
        self.assertIn("retrieval", cats)

    def test_hash_stable_and_sensitive(self):
        h = verifier.canary_set_hash()
        self.assertEqual(len(h), 64)
        self.assertEqual(h, verifier.canary_set_hash(copy.deepcopy(verifier.CANARIES)))
        tampered = copy.deepcopy(verifier.CANARIES)
        tampered[0]["messages"][0]["content"] += "x"
        self.assertNotEqual(h, verifier.canary_set_hash(tampered))


class NumericTest(unittest.TestCase):
    def test_prob_from_logprob(self):
        self.assertAlmostEqual(verifier.prob_from_logprob(LOG_HALF), 0.5)
        self.assertAlmostEqual(verifier.prob_from_logprob(0.0), 1.0)
        for bad in (0.1, None, "x", math.inf, float("nan"), True):
            with self.assertRaises(verifier.IncompleteEvidenceError):
                verifier.prob_from_logprob(bad)

    def test_distribution_residual_bucket(self):
        dist, residual, residual_lp = verifier.distribution_from_topk([
            {"token": "a", "logprob": LOG_HALF},
            {"token": "b", "logprob": LOG_QUARTER},
            {"token": "a", "logprob": math.log(0.25)},  # duplicate keeps the max
        ])
        self.assertAlmostEqual(dist["a"], 0.5)
        self.assertAlmostEqual(dist["b"], 0.25)
        self.assertAlmostEqual(residual, 0.25)
        self.assertAlmostEqual(residual_lp, math.log(0.25))

    def test_distribution_full_support_has_no_residual(self):
        dist, residual, residual_lp = verifier.distribution_from_topk(
            [{"token": "a", "logprob": 0.0}])
        self.assertEqual(dist, {"a": 1.0})
        self.assertEqual(residual, 0.0)
        self.assertIsNone(residual_lp)

    def test_distribution_rejects_bad_evidence(self):
        with self.assertRaises(verifier.IncompleteEvidenceError):
            verifier.distribution_from_topk([])
        with self.assertRaises(verifier.IncompleteEvidenceError):
            verifier.distribution_from_topk(None)
        with self.assertRaises(verifier.IncompleteEvidenceError):  # sums to 2
            verifier.distribution_from_topk(
                [{"token": "a", "logprob": 0.0}, {"token": "b", "logprob": 0.0}])
        with self.assertRaises(verifier.IncompleteEvidenceError):
            verifier.distribution_from_topk([{"logprob": 0.0}])
        with self.assertRaises(verifier.IncompleteEvidenceError):
            verifier.distribution_from_topk([{"token": "a", "logprob": 0.5}])

    def test_tv_distance_known_values(self):
        a = ({"x": 0.5, "y": 0.25}, 0.25)
        self.assertEqual(verifier.tv_distance(a[0], a[1], a[0], a[1]), 0.0)
        # |x .25| + |y .25| + |z .25| + |residual .25| all halved = 0.5
        b = ({"x": 0.25, "z": 0.25}, 0.5)
        self.assertAlmostEqual(verifier.tv_distance(a[0], a[1], b[0], b[1]), 0.5)
        # residual-only shift: |x .2| + |residual .2| halved = 0.2
        self.assertAlmostEqual(
            verifier.tv_distance({"x": 0.75}, 0.25, {"x": 0.95}, 0.05), 0.2)
        # disjoint supports with full mass each: TV = 1
        self.assertAlmostEqual(
            verifier.tv_distance({"x": 1.0}, 0.0, {"y": 1.0}, 0.0), 1.0)

    def test_threshold_defaults_and_validation(self):
        t = verifier.Thresholds()
        self.assertEqual((t.min_pass_rate, t.min_category_pass_rate, t.max_mean_tv,
                          t.max_tv, t.min_top1_agreement),
                         (0.90, 0.80, 0.10, 0.30, 0.90))
        for kwargs in ({"min_pass_rate": 1.5}, {"min_category_pass_rate": -0.1},
                       {"max_mean_tv": 3.0}, {"max_tv": float("nan")},
                       {"min_top1_agreement": True}, {"min_pass_rate": "0.9"}):
            with self.assertRaises(ValueError):
                verifier.Thresholds(**kwargs)


class EndpointTest(unittest.TestCase):
    def test_accepts_loopback_forms(self):
        cases = {
            8080: "http://127.0.0.1:8080/v1/chat/completions",
            "8081": "http://127.0.0.1:8081/v1/chat/completions",
            "http://127.0.0.1:8080": "http://127.0.0.1:8080/v1/chat/completions",
            "http://127.0.0.1:8080/v1": "http://127.0.0.1:8080/v1/chat/completions",
            "http://127.0.0.1:8080/v1/chat/completions": "http://127.0.0.1:8080/v1/chat/completions",
            "http://localhost:9090/v1/": "http://localhost:9090/v1/chat/completions",
            "http://[::1]:8080/v1": "http://[::1]:8080/v1/chat/completions",
            "https://127.0.0.1:8443/v1": "https://127.0.0.1:8443/v1/chat/completions",
        }
        for given, want in cases.items():
            self.assertEqual(verifier.parse_endpoint(given), want, given)

    def test_rejects_non_loopback_and_malformed(self):
        bad = ["https://api.openai.com/v1", "http://8.8.8.8:8080",
               "http://192.168.1.5:8080", "http://example.com:8080",
               "http://0.0.0.0:8080", "http://127.0.0.1@evil.com:80",
               "ftp://127.0.0.1:21", "http://127.0.0.1:8080/v1?x=1",
               "http://127.0.0.1:8080/v1#frag", "", "  ", 0, 70000,
               "http://127.0.0.1:99999", None, True, "localhost:8080"]
        for given in bad:
            with self.assertRaises(verifier.EndpointError, msg=repr(given)):
                verifier.parse_endpoint(given)

    def test_run_endpoint_rejects_before_any_network(self):
        with self.assertRaises(verifier.EndpointError):
            verifier.run_endpoint("http://192.0.2.44:8080", MODEL)


class GraderTest(unittest.TestCase):
    def canary(self, cid):
        return next(c for c in verifier.CANARIES if c["id"] == cid)

    def test_exact_is_case_sensitive_but_whitespace_tolerant(self):
        c = self.canary("canary-01")
        self.assertTrue(verifier.grade(c, "  K-418\n"))
        self.assertFalse(verifier.grade(c, "k-418"))
        self.assertFalse(verifier.grade(c, "K-419"))

    def test_contains_code_all_and_any(self):
        c = self.canary("canary-12")
        self.assertTrue(verifier.grade(c, "def square(x):\n    return x * x\n"))
        self.assertTrue(verifier.grade(c, "def square(x): return x ** 2"))
        self.assertFalse(verifier.grade(c, "def square(x):\n    return x + x"))
        self.assertFalse(verifier.grade(c, "return x * x"))

    def test_json_deep_equal_and_fence_tolerant(self):
        c = self.canary("canary-21")
        self.assertTrue(verifier.grade(
            c, '```json\n{"currency": "NOK", "capital": "Oslo"}\n```'))
        self.assertFalse(verifier.grade(c, '{"capital": "Oslo", "currency": "SEK"}'))
        self.assertFalse(verifier.grade(c, "Oslo, NOK"))
        self.assertFalse(verifier.grade(c, '{"capital": "Oslo"}'))

    def test_tool_content_json_and_native_calls(self):
        c = self.canary("canary-15")
        self.assertTrue(verifier.grade(
            c, '{"tool": "get_weather", "arguments": {"city": "Amersfoort"}}'))
        self.assertTrue(verifier.grade(c, "", [
            {"name": "get_weather", "arguments": {"city": "Amersfoort"}}]))
        self.assertFalse(verifier.grade(
            c, '{"tool": "get_weather", "arguments": {"city": "Utrecht"}}'))
        self.assertFalse(verifier.grade(c, "", [
            {"name": "search_web", "arguments": {"city": "Amersfoort"}}]))
        self.assertFalse(verifier.grade(c, "Amersfoort"))

    def test_native_calls_via_run_path(self):
        # OpenAI-shaped native tool_call + logprobs grade as a pass.
        def send(body):
            canary = BY_PROMPT[body["messages"][-1]["content"]]
            if canary["expect"]["kind"] == "tool":
                e = canary["expect"]
                return {"choices": [{"message": {"role": "assistant", "content": None,
                        "tool_calls": [{"function": {"name": e["tool"],
                            "arguments": json.dumps(e["arguments"])}}]},
                        "logprobs": {"content": [{"token": e["tool"], "logprob": LOG_HALF,
                        "top_logprobs": [{"token": e["tool"], "logprob": LOG_HALF},
                                         {"token": "__other__", "logprob": LOG_QUARTER}]}]}}]}
            return canned_response(body, "correct")
        results = verifier.run_canaries(MODEL, send)
        tool_rows = [r for r in results if r["category"] == "tool"]
        self.assertTrue(all(r["passed"] for r in tool_rows))


class RunCanariesTest(unittest.TestCase):
    def test_correct_run_records_full_evidence(self):
        captured = []
        results = verifier.run_canaries(MODEL, fake_send("correct", captured))
        self.assertEqual(len(results), 32)
        self.assertTrue(all(r["passed"] for r in results))
        self.assertTrue(all(r["evidence_complete"] for r in results))
        for r in results:
            self.assertAlmostEqual(r["residual_prob"], 0.25)
            self.assertAlmostEqual(r["first_logprob"], LOG_HALF)
            self.assertEqual(r["topk_returned"], 2)
            self.assertEqual(len(r["topk"]), 2)
            self.assertIsNone(r["error"])
        self.assertEqual(len(captured), 32)
        for body in captured:
            self.assertEqual(body["model"], MODEL)
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(body["logprobs"])
            self.assertEqual(body["top_logprobs"], 20)
            self.assertFalse(body["stream"])

    def test_missing_logprobs_fail_evidence_but_grade_answers(self):
        results = verifier.run_canaries(MODEL, fake_send("no_logprobs"))
        self.assertTrue(all(not r["evidence_complete"] for r in results))
        self.assertTrue(all(r["first_token"] is None for r in results))
        self.assertTrue(all(r["passed"] for r in results))  # answers were right
        self.assertTrue(all("logprobs" in r["error"] for r in results))

    def test_missing_topk_fails_evidence(self):
        results = verifier.run_canaries(MODEL, fake_send("no_topk"))
        self.assertTrue(all(not r["evidence_complete"] for r in results))
        self.assertTrue(all(r["topk"] == [] for r in results))

    def test_transport_error_recorded_per_canary(self):
        prompt = verifier.CANARIES[0]["messages"][0]["content"]
        results = verifier.run_canaries(MODEL, fake_send("correct", fail_prompt=prompt))
        self.assertFalse(results[0]["evidence_complete"])
        self.assertIn("OSError", results[0]["error"])
        self.assertTrue(all(r["evidence_complete"] for r in results[1:]))

    def test_invalid_probability_sum_fails_evidence(self):
        def send(body):
            return {"choices": [{"message": {"content": "x"},
                    "logprobs": {"content": [{"token": "x", "logprob": 0.0,
                    "top_logprobs": [{"token": "x", "logprob": 0.0},
                                     {"token": "y", "logprob": 0.0}]}]}}]}
        results = verifier.run_canaries(MODEL, send)
        self.assertTrue(all(not r["evidence_complete"] for r in results))

    def test_argument_validation(self):
        with self.assertRaises(ValueError):
            verifier.run_canaries("", fake_send())
        with self.assertRaises(ValueError):
            verifier.run_canaries(MODEL, fake_send(), top_k=21)
        with self.assertRaises(ValueError):
            verifier.run_canaries(MODEL, fake_send(), top_k=0)


class BaselineCompareTest(unittest.TestCase):
    def setUp(self):
        self.results = correct_results()
        self.baseline = verifier.make_baseline(self.results, MODEL, REVISION, TOKENIZER)

    def compare(self, candidate, model=MODEL, revision=REVISION, tokenizer=TOKENIZER, thresholds=None, baseline=None):
        return verifier.compare(baseline or self.baseline, candidate, model, revision, tokenizer, thresholds)

    def test_make_baseline_binding(self):
        b = self.baseline
        self.assertEqual(b["schema"], verifier.SCHEMA)
        self.assertEqual(b["version"], 1)
        self.assertEqual((b["model"], b["model_revision"], b["tokenizer"]), (MODEL, REVISION, TOKENIZER))
        self.assertEqual(b["canary_hash"], verifier.canary_set_hash())
        self.assertEqual([r["id"] for r in b["results"]], [c["id"] for c in verifier.CANARIES])

    def test_make_baseline_rejects_gaps(self):
        with self.assertRaises(verifier.IncompleteEvidenceError):
            verifier.make_baseline(self.results[:-1], MODEL, REVISION, TOKENIZER)
        with self.assertRaises(verifier.BaselineError):
            verifier.make_baseline(self.results, MODEL, "", TOKENIZER)
        with self.assertRaises(verifier.BaselineError):
            verifier.make_baseline(self.results, MODEL, REVISION, None)
        no_evidence = verifier.run_canaries(MODEL, fake_send("no_logprobs"))
        with self.assertRaises(verifier.IncompleteEvidenceError):
            verifier.make_baseline(no_evidence, MODEL, REVISION, TOKENIZER)

    def test_save_load_roundtrip_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "baseline.json"
            verifier.save_baseline(path, self.baseline)
            self.assertEqual(verifier.load_baseline(path), self.baseline)
            with self.assertRaises(FileExistsError):
                verifier.save_baseline(path, self.baseline)
            verifier.save_baseline(path, self.baseline, overwrite=True)
            self.assertEqual(verifier.load_baseline(path)["model_revision"], REVISION)

    def test_load_rejects_tampered_files(self):
        def tamper(mutate):
            data = copy.deepcopy(self.baseline)
            mutate(data)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "b.json"
                path.write_text(json.dumps(data))
                return verifier.load_baseline(path)
        with self.assertRaises(verifier.BaselineError):  # tokenizer unbound
            tamper(lambda b: b.pop("tokenizer"))
        with self.assertRaises(verifier.BaselineError):  # missing canary row
            tamper(lambda b: b["results"].pop())
        with self.assertRaises(verifier.IncompleteEvidenceError):  # evidence flag
            tamper(lambda b: b["results"][0].update(evidence_complete=False))
        with self.assertRaises(verifier.IncompleteEvidenceError):  # residual mismatch
            tamper(lambda b: b["results"][0].update(residual_prob=0.9))
        with self.assertRaises(verifier.BaselineError):  # wrong schema
            tamper(lambda b: b.update(schema="other"))

    def test_compare_identical_passes(self):
        report = self.compare(correct_results())
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(report["reasons"], [])
        self.assertTrue(report["binding_ok"])
        m = report["metrics"]
        self.assertEqual(m["candidate_pass_rate"], 1.0)
        self.assertEqual(m["complete_pairs"], 32)
        self.assertAlmostEqual(m["mean_tv"], 0.0)
        self.assertAlmostEqual(m["max_tv"], 0.0)
        self.assertEqual(m["top1_agreement"], 1.0)
        self.assertTrue(all(v == 1.0 for v in m["per_category_pass_rate"].values()))

    def test_compare_divergent_fails_on_tv_and_top1(self):
        report = self.compare(verifier.run_canaries(MODEL, fake_send("divergent")))
        self.assertEqual(report["verdict"], "fail")
        self.assertEqual(report["metrics"]["candidate_pass_rate"], 1.0)
        # Per canary: |.5-0| + |.25-.05| + |0-.9| + |.25-.05| all halved = 0.9
        self.assertAlmostEqual(report["metrics"]["mean_tv"], 0.9)
        self.assertAlmostEqual(report["metrics"]["max_tv"], 0.9)
        self.assertEqual(report["metrics"]["top1_agreement"], 0.0)
        for reason in ("below_threshold:max_mean_tv", "below_threshold:max_tv",
                       "below_threshold:min_top1_agreement"):
            self.assertIn(reason, report["reasons"])

    def test_compare_explicit_loose_thresholds_pass_divergent(self):
        loose = verifier.Thresholds(max_mean_tv=1.0, max_tv=1.0, min_top1_agreement=0.0)
        report = self.compare(verifier.run_canaries(MODEL, fake_send("divergent")), thresholds=loose)
        self.assertEqual(report["verdict"], "pass")

    def test_compare_quality_failure_fails_despite_zero_tv(self):
        wrong = verifier.run_canaries(MODEL, fake_send("wrong"))
        bad_baseline = verifier.make_baseline(wrong, MODEL, REVISION, TOKENIZER)
        report = self.compare(wrong, baseline=bad_baseline)
        self.assertEqual(report["verdict"], "fail")
        self.assertAlmostEqual(report["metrics"]["mean_tv"], 0.0)
        self.assertEqual(report["metrics"]["candidate_pass_rate"], 0.0)
        self.assertIn("below_threshold:min_pass_rate", report["reasons"])
        self.assertIn("below_threshold:min_category_pass_rate:retrieval", report["reasons"])

    def test_compare_binding_mismatches_fail(self):
        for kwargs, field in (({"revision": "other-rev"}, "model_revision"),
                              ({"tokenizer": "other-tok"}, "tokenizer"),
                              ({"model": "other-model"}, "model")):
            report = self.compare(correct_results(), **kwargs)
            self.assertEqual(report["verdict"], "fail", field)
            self.assertFalse(report["binding_ok"])
            self.assertIn("binding_mismatch:%s" % field, report["reasons"])
        tampered = copy.deepcopy(self.baseline)
        tampered["canary_hash"] = "0" * 64
        report = self.compare(correct_results(), baseline=tampered)
        self.assertIn("binding_mismatch:canary_hash", report["reasons"])

    def test_compare_missing_evidence_never_passes(self):
        report = self.compare(verifier.run_canaries(MODEL, fake_send("no_logprobs")))
        self.assertEqual(report["verdict"], "fail")
        self.assertTrue(any(r.startswith("missing_evidence:") for r in report["reasons"]))
        self.assertEqual(report["metrics"]["complete_pairs"], 0)
        short = correct_results()[:-1]
        report = self.compare(short)
        self.assertIn("missing_evidence:canary-32:candidate", report["reasons"])
        self.assertAlmostEqual(report["metrics"]["candidate_pass_rate"], 31 / 32)


class LoopbackHttpTest(unittest.TestCase):
    def test_real_http_roundtrip_to_loopback_server(self):
        server, captured = make_server("correct")
        try:
            port = server.server_address[1]
            results = verifier.run_endpoint("http://127.0.0.1:%d/v1" % port, MODEL)
        finally:
            server.shutdown()
            server.server_close()
        self.assertTrue(all(r["passed"] and r["evidence_complete"] for r in results))
        self.assertEqual(len(captured), 32)
        self.assertTrue(all(c["path"] == "/v1/chat/completions" for c in captured))
        self.assertTrue(all(c["body"]["logprobs"] and c["body"]["top_logprobs"] == 20 for c in captured))
        self.assertTrue(all("application/json" in c["content_type"] for c in captured))


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = verifier.main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def test_canaries_command(self):
        code, out, _err = run_cli(["canaries"])
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["count"], 32)
        self.assertEqual(payload["canary_hash"], verifier.canary_set_hash())

    def test_baseline_then_compare_pass_and_diverge(self):
        with tempfile.TemporaryDirectory() as d:
            base_path = Path(d) / "baseline.json"
            report_path = Path(d) / "report.json"
            server, _cap = make_server("correct")
            try:
                port = server.server_address[1]
                args = ["--endpoint", "http://127.0.0.1:%d" % port, "--model", MODEL,
                        "--model-revision", REVISION, "--tokenizer", TOKENIZER]
                code, out, err = run_cli(["baseline", *args, "--out", str(base_path)])
                self.assertEqual(code, 0, err)
                saved = json.loads(base_path.read_text())
                self.assertEqual(saved["model_revision"], REVISION)
                self.assertEqual(saved["tokenizer"], TOKENIZER)
                code, out, err = run_cli(["compare", *args, "--baseline", str(base_path),
                                          "--report", str(report_path)])
                self.assertEqual(code, 0, err)
                report = json.loads(out)
                self.assertEqual(report["verdict"], "pass")
                self.assertEqual(json.loads(report_path.read_text())["verdict"], "pass")
                # Existing baseline is refused without --overwrite.
                code, _o, _e = run_cli(["baseline", *args, "--out", str(base_path)])
                self.assertEqual(code, 2)
                # Wrong revision binding fails the compare.
                wrong_rev = ["--endpoint", "http://127.0.0.1:%d" % port, "--model", MODEL,
                             "--model-revision", "nope", "--tokenizer", TOKENIZER]
                code, out, err = run_cli(["compare", *wrong_rev, "--baseline", str(base_path)])
                self.assertEqual(code, 1, err)
                self.assertIn("binding_mismatch:model_revision", json.loads(out)["reasons"])
            finally:
                server.shutdown()
                server.server_close()
            server2, _cap2 = make_server("divergent")
            try:
                port2 = server2.server_address[1]
                args2 = ["--endpoint", "http://127.0.0.1:%d" % port2, "--model", MODEL,
                         "--model-revision", REVISION, "--tokenizer", TOKENIZER]
                code, out, err = run_cli(["compare", *args2, "--baseline", str(base_path)])
                self.assertEqual(code, 1, err)
                self.assertEqual(json.loads(out)["verdict"], "fail")
            finally:
                server2.shutdown()
                server2.server_close()

    def test_baseline_missing_logprobs_fails_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            out_path = Path(d) / "baseline.json"
            server, _cap = make_server("no_logprobs")
            try:
                port = server.server_address[1]
                code, _o, err = run_cli(["baseline", "--endpoint", str(port), "--model", MODEL,
                                         "--model-revision", REVISION, "--tokenizer", TOKENIZER,
                                         "--out", str(out_path)])
            finally:
                server.shutdown()
                server.server_close()
            self.assertEqual(code, 1, err)
            self.assertFalse(out_path.exists())

    def test_cli_rejects_non_loopback_endpoint(self):
        with tempfile.TemporaryDirectory() as d:
            code, _o, err = run_cli(["baseline", "--endpoint", "http://192.0.2.44:8080",
                                     "--model", MODEL, "--model-revision", REVISION,
                                     "--tokenizer", TOKENIZER, "--out", str(Path(d) / "b.json")])
            self.assertEqual(code, 2)
            self.assertIn("loopback", err)

    def test_cli_rejects_tampered_baseline_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.json"
            path.write_text(json.dumps({"schema": verifier.SCHEMA, "version": 1}))
            server, _cap = make_server("correct")
            try:
                port = server.server_address[1]
                code, _o, err = run_cli(["compare", "--endpoint", str(port), "--model", MODEL,
                                         "--model-revision", REVISION, "--tokenizer", TOKENIZER,
                                         "--baseline", str(path)])
            finally:
                server.shutdown()
                server.server_close()
            self.assertEqual(code, 2, err)


if __name__ == "__main__":
    unittest.main()
