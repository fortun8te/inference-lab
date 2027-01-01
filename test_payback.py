import unittest
from payback import demo, evaluate


class Payback(unittest.TestCase):
    def test_strict_payback(self):
        for count, net in [(10, -250), (20, 0), (21, 25)]:
            row, = evaluate(demo(), 500, count)
            self.assertEqual(row["first_profitable_batch"], 21)
            self.assertEqual(row["net_ms_at_requested_volume"], net)
            self.assertEqual(row["decision"] == "keep baseline", count <= 20)

    def test_slowest_pair_and_whole_batches(self):
        packet = demo()
        cell = packet["cells"][0]
        cell["lanes"] = 4
        for arm in cell["arms"]:
            arm["rows"] *= 4
        cell["arms"][2]["seconds"] = .105
        row, = evaluate(packet, 500, 25)
        self.assertEqual(row["first_profitable_batch"], 26)
        self.assertEqual(row["decision"], "keep baseline")

    def test_invalid_evidence(self):
        for key, value in [("round", 2), ("pair", 1), ("arm", "B"), ("correct", False),
                           ("seconds", float("nan")), ("rows", []), ("seconds", True)]:
            packet = demo()
            packet["cells"][0]["arms"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate(packet, 500, 30)
        for key, value in [("correct", False), ("context_ok", False), ("prompt_tokens", 3550)]:
            packet = demo()
            packet["cells"][0]["arms"][1]["rows"][0][key] = value
            with self.assertRaises(ValueError):
                evaluate(packet, 500, 30)

    def test_headline_alone_cannot_win(self):
        packet = demo()
        arms = packet["cells"][0]["arms"]
        arms[1]["seconds"] = .13
        self.assertEqual(evaluate(packet, 0, 200)[0]["decision"], "keep baseline")
        del arms[4:]
        self.assertEqual(evaluate(packet, 0, 200)[0]["decision"], "keep baseline")

    def test_mismatch_and_invalid_volume(self):
        for setup, count in [(-1, 1), (500, 0), (float("inf"), 1)]:
            with self.assertRaises(ValueError):
                evaluate(demo(), setup, count)
        packet = demo()
        packet["workers"][0]["tokenizer"] = "other"
        with self.assertRaises(ValueError):
            evaluate(packet, 500, 30)

    def test_sweep_output_round_trip(self):
        import json
        from test_sweep import SweepTests, record

        receipt, _ = SweepTests().run_screen(record, lanes=2)
        receipt["workers"] = demo()["workers"]
        row, = evaluate(json.loads(json.dumps(receipt)), 2000, 3)
        self.assertEqual(row["first_profitable_batch"], 3)
        self.assertEqual(row["net_ms_at_requested_volume"], 1000)
