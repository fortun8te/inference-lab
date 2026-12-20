from pathlib import Path
import tempfile
import unittest
import refine
import verifier


class Refinement(unittest.TestCase):
    def trial(self, ns, bad=False):
        def sample(v,i,t):
            return dict(duration_ns=100 if v=="a" else ns,values=[0 if v=="a" or not bad else 1])
        return refine.evaluate(sample,"a","b")

    def test_quality_before_speed(self):
        self.assertEqual(self.trial(20,True)["verdict"],"parity-fail")
        self.assertEqual(self.trial(80)["verdict"],"candidate")
        self.assertEqual(self.trial(100)["verdict"],"screen-only")

    def test_pruning(self):
        self.assertEqual(len(self.trial(130)["arms"]),2)
        self.assertEqual(self.trial(float("nan"))["verdict"],"invalid")

    def test_shared_kl(self):
        self.assertEqual(verifier.shared_kl({"x":.3},{"x":.3}),0)
        self.assertGreater(verifier.shared_kl({"x":.3},{"x":.5}),0)
        with self.assertRaises(ValueError):
            verifier.shared_kl({"x":.3},{"y":.3})

    @unittest.skipUnless(__import__("os").name=="posix","POSIX fixture")
    def test_saved_chain(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            adapter=root/"measure"
            adapter.write_text("""#!/usr/bin/env python3
import json,sys
x=json.load(sys.stdin)
print(json.dumps(dict(duration_ns=dict(a=100,b=80,c=95)[x["variant"]],values=[1,2])))
""")
            adapter.chmod(0o700)
            config=dict(adapter=str(adapter),reference="a",variants=["b","c"])
            self.assertEqual(refine.run(config,root)["outcomes"],["planned"]*2)
            result=refine.run(config,root,True)
            self.assertEqual(result["best"],"b")
            self.assertEqual(result,refine.run(config,root))
