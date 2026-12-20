import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import micro


class Micro(unittest.TestCase):
    def test_hot_target(self):
        self.assertEqual(micro.target({"stage1":{"top5":[{"name":"cuda_RMSNorm_f32"}]}})[0],"rmsnorm")
        self.assertEqual(micro.run(None,None,"mac",{"top5":[{"name":"attn"}]})["state"],"unsupported")

    def test_each_gate(self):
        for i,name in enumerate(micro.STAGES):
            f=[True]*5
            f[i]=False
            self.assertEqual(micro.gate({"stages":f}),name)
        self.assertTrue(micro.gate({"stages":[True]*4}))

    def test_thresholds(self):
        def sample(n):
            return micro.metric(dict(durations_ns=[n]*30,bytes_moved=1000),"mac")
        a=sample(100)
        self.assertTrue(micro.judge([a,sample(90),sample(90),a])["keep"])
        self.assertFalse(micro.judge([a,sample(99),sample(99),a])["keep"])
        self.assertFalse(micro.judge([a,sample(80),sample(92),a])["keep"])
        for x in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                sample(x)
        self.assertIsNone(micro.stop(4,.879,1.99))
        for args in [(5,.2,1.1),(0,.88,1.1),(0,.5,2)]:
            self.assertTrue(micro.stop(*args))

    def test_git_isolation_and_failed_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"repo"
            root.mkdir()
            (root/"kernels").mkdir()
            (root/"data").mkdir()
            (root/"data/kernel_idioms.jsonl").write_text("")
            source=root/"kernels/rmsnorm_metal.mm"
            source.write_text("constexpr uint32_t kCandidateThreads = 256;")
            micro.git(root,"init","-q")
            micro.git(root,"add",".")
            micro.git(root,"-c","user.name=Demo","-c","user.email=demo@localhost","commit","-qm","fixture")
            calls=[]
            def run(repo,v,phase,m,ctx):
                mod="128" in (repo/"kernels/rmsnorm_metal.mm").read_text()
                if phase=="gate":
                    return dict(stages=[True,True,True,v=="reference" or mod,True])
                calls.append(v)
                return dict(bytes_moved=1000,durations_ns=[100 if v=="reference" else 90]*30)
            r=micro.run(root,Path(tmp)/"state","mac",execute=True,variants=(128,64),worker=run)
            self.assertEqual(r["winner"]["threads"],128)
            self.assertEqual(calls.count("candidate"),2)
            self.assertIn("128",(Path(r["job"])/"work/kernels/rmsnorm_metal.mm").read_text())
            self.assertIn("256",source.read_text())

    def test_no_timing_after_failed_control(self):
        with self.assertRaises(ValueError):
            micro.metric(dict(durations_ns=[1]*29,bytes_moved=200),"pc-5080")

if __name__=="__main__":
    unittest.main()

class MacLab(unittest.TestCase):
    def test_mac_threshold_and_reference(self):
        self.assertIsNone(micro.stop(4,.849,1.9,"mac"))
        self.assertIsNotNone(micro.stop(4,.85,1.9,"mac"))
        self.assertIsNone(micro.stop(4,.85,1.9,"pc-5080"))
        ledger=[dict(machine="mac",op="rmsnorm",idea="SIMD reduction"),
                dict(machine="both",op="review",idea="verify tails",kind="anti_pattern")]
        context=micro.memory(ledger,[],"rmsnorm","mac")
        self.assertEqual(context["anti_patterns"][0]["risk"],"verify tails")
        self.assertEqual(context["ideas"][0]["idea"],"SIMD reduction")
