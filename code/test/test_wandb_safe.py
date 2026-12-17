import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from wandb_safe import start_wandb


class FakeWandb:
    def __init__(self, fail_online=False, fail_offline=False, run=None):
        self.fail_online, self.fail_offline, self.run, self.calls = fail_online, fail_offline, run, []

    def init(self, mode="online", **kw):
        self.calls.append(mode)
        if self.fail_online if mode == "online" else self.fail_offline:
            raise RuntimeError("HTTP 500")
        self.run = kw


class TestWandbSafe(unittest.TestCase):
    def test_online(self):
        w = FakeWandb()
        self.assertEqual(start_wandb("r", w), "online")
        self.assertEqual((w.calls, w.run["name"]), (["online"], "r"))

    def test_outage_goes_offline(self):
        w = FakeWandb(fail_online=True)
        self.assertEqual(start_wandb("r", w), "offline")
        self.assertEqual(w.calls, ["online", "offline"])

    def test_both_fail(self):
        self.assertEqual(start_wandb("r", FakeWandb(True, True)), "none")

    def test_existing_run_is_kept(self):
        w = FakeWandb(run={"name": "x"})
        self.assertEqual(start_wandb("r", w), "online")
        self.assertEqual(w.calls, [])


if __name__ == "__main__":
    unittest.main()
