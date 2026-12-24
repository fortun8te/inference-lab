import json
from pathlib import Path
import tempfile
import unittest
import lab


class Bench(unittest.TestCase):
    def test_grouped_query(self):
        c=dict(num_key_value_heads=8,head_dim=128,num_hidden_layers=32)
        self.assertEqual(lab.plan(c,8192,2,16,16,8)["kv_gib"],2)
        self.assertEqual(lab.plan(c,8192,2,16,9,8)["status"],"over budget")
        for field in ("layer_types","sliding_window","kv_lora_rank"):
            self.assertNotIn("kv_gib",lab.plan(dict(c,**{field:1}),8192,2,16,9,8))

    def test_incomplete(self):
        self.assertEqual(lab.judge([])["verdict"],"incomplete")

    def test_judge_single_task_default_and_invalid_batch_size(self):
        rows = [dict(arm=x, seconds=2, correct=True) for x in "ABBA"]
        self.assertEqual(lab.judge(rows)["tasks_min_a"], 30)
        self.assertEqual(lab.judge(rows)["tasks_min_b"], 30)
        for invalid in (0, -1, 1.5, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                lab.judge(rows, tasks_per_batch=invalid)

    def test_drift(self):
        rows = [dict(arm=x,seconds=1 if x=="B" else 2,correct=True) for x in "ABBAABBA"]
        self.assertEqual(lab.judge(rows)["verdict"],"candidate")
        rows[-1]["seconds"]=4
        self.assertEqual(lab.judge(rows)["verdict"],"noisy")
        rows[1]["correct"]=False
        self.assertEqual(lab.judge(rows)["verdict"],"quality-fail")

    def test_stale_cache_is_caught(self):
        def stale(arm,body):
            return {"choices":[{"message":{"content":"wrong"}}]}
        self.assertEqual(lab.trial("x",stale)["verdict"],"quality-fail")

    def test_matched_engines(self):
        prompts={"A":[],"B":[]}
        def echo(arm,body):
            text=body["messages"][0]["content"]
            prompts[arm].append(text)
            return {"choices":[{"message":{"content":text.split("code: ")[1][:6]}}]}
        r=lab.trial("x",echo,compare=True)
        self.assertEqual(prompts["A"],prompts["B"])
        self.assertTrue(all(x["correct"] for x in r["arms"]))
        self.assertTrue(all(x["cached_tokens"] is None for x in r["arms"]))

    def test_watch_dedup_and_partial_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"db"
            def feed(repo):
                return [dict(number=1,title="cache",head={"sha":"abc"},state="closed",html_url="url")]
            self.assertEqual(lab.watch(["example"],p,feed)["changes"][0]["status"],"closed")
            self.assertFalse(lab.watch(["example"],p,feed)["changes"])
            def fail(repo):
                raise OSError()
            self.assertEqual(lab.watch(["example"],p,fail)["errors"],["example"])
            self.assertIn("1",json.loads(p.read_text())["example"])

if __name__=="__main__":
    unittest.main()

class Periodic(unittest.TestCase):
    def test_profile_and_dedupe(self):
        import schedule
        def echo(port,body):
            key = body["messages"][0]["content"].split("code: ")[1][:6]
            return {"choices":[{"message":{"content":key}}]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p=dict(model="toy",port=8080,machine="cpu",revision="weights",engine="build")
            self.assertEqual(schedule.run(root,[p],send=echo)["toy"],"disabled")
            p["dedicated"]=True
            schedule.run(root,[p],send=echo)
            self.assertEqual(schedule.run(root,[p],send=echo)["toy"],"recent")
            p["engine"]="new"
            (root/"pause").touch()
            self.assertEqual(schedule.run(root,[p],send=echo)["toy"],"disabled")

class LaunchEvidence(unittest.TestCase):
    def test_records_first_event_only(self):
        import milestones
        with tempfile.TemporaryDirectory() as d:
            args=(Path(d),"model","rev","mac")
            milestones.record(*args,"start",now=10)
            milestones.record(*args,"plan",now=15)
            result=milestones.record(*args,"plan",now=30)
            self.assertEqual(result["seconds"]["plan"],5)
            self.assertIsNone(result["seconds"]["pass"])
            with self.assertRaises(ValueError):
                milestones.record(*args,"live",now=40)
