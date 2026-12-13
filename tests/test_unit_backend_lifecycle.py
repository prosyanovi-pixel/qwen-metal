import os
import sys
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import server_backend as sb  # noqa: E402


class _FakeEngine:
    instances = []

    def __init__(self, *a, **kw):
        self.closed = False
        _FakeEngine.instances.append(self)

    def close(self):
        self.closed = True


REG = {"models": {
    "m1": {"manifest": "m1.json", "bin": "m1.bin", "label": "M1"},
    "m2": {"manifest": "m2.json", "bin": "m2.bin", "label": "M2"},
}}


class TestBackendLifecycle(unittest.TestCase):
    def setUp(self):
        _FakeEngine.instances = []
        self.patches = [
            mock.patch.object(sb, "load_registry", return_value=REG),
            mock.patch.object(sb.repl, "Engine", _FakeEngine),
            mock.patch.object(sb.repl, "use_tokenizer", lambda *a, **k: None),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])

    def test_load_unload_reload(self):
        b = sb.Backend("m1", ctx=1024)
        self.assertTrue(b.loaded)
        self.assertEqual(len(_FakeEngine.instances), 1)
        self.assertTrue(b.unload())
        self.assertFalse(b.loaded)
        self.assertTrue(_FakeEngine.instances[0].closed)
        self.assertFalse(b.unload())
        b.ensure("m1")
        self.assertTrue(b.loaded)
        self.assertEqual(len(_FakeEngine.instances), 2)
        b.close()
        self.assertFalse(b.loaded)

    def test_switch_closes_old(self):
        b = sb.Backend("m1", ctx=1024)
        first = _FakeEngine.instances[0]
        b.switch("m2")
        self.assertEqual(b.model_id, "m2")
        self.assertTrue(first.closed)
        self.assertEqual(len(_FakeEngine.instances), 2)
        b.close()

    def test_idle_unload(self):
        b = sb.Backend("m1", ctx=1024, idle_unload=1)
        self.assertTrue(b.loaded)
        deadline = time.time() + 5
        while b.loaded and time.time() < deadline:
            time.sleep(0.2)
        self.assertFalse(b.loaded)
        b.close()

    def test_status(self):
        b = sb.Backend("m1", ctx=2048, kv_int8=True)
        st = b.status()
        self.assertTrue(st["loaded"])
        self.assertEqual(st["model"], "m1")
        self.assertEqual(st["ctx"], 2048)
        self.assertTrue(st["kv_i8"])
        b.close()


if __name__ == "__main__":
    unittest.main()
