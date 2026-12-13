import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

BIN = os.path.join(ROOT, "bin", "engine")
MAN = "manifest_int8.json"
MODEL = "model_int8.bin"
HAVE = (os.path.exists(BIN) and
        os.path.exists(os.path.join(ROOT, "models", MAN)) and
        os.path.exists(os.path.join(ROOT, "models", MODEL)))

if HAVE:
    import contextlib
    with open(os.devnull, "w") as _dn, contextlib.redirect_stderr(_dn), contextlib.redirect_stdout(_dn):
        import repl  # noqa: E402


@unittest.skipUnless(HAVE, "нужны bin/engine и models/model_int8.bin")
class TestEngineIntegration(unittest.TestCase):
    def _engine(self, kv_int8=False):
        return repl.Engine(MAN, MODEL, 512, None, kv_int8=kv_int8)

    def test_kv_int8_smoke(self):
        eng = self._engine(kv_int8=True)
        try:
            eng.reset()
            eng.feed(repl.tok.encode("Hello", add_special_tokens=False))
            out = []
            eng.gen(3, 0.0, 0, 1.0, out.append)
            self.assertGreater(len(out), 0)
        finally:
            eng.close()

    def test_prefix_rewind_matches_fresh(self):
        eng = self._engine()
        try:
            prefix = repl.tok.encode("Hello, my name is", add_special_tokens=False)
            extra = repl.tok.encode(" and I like", add_special_tokens=False)

            eng.reset(); eng.feed(prefix)
            a = []; eng.gen(4, 0.0, 0, 1.0, a.append)

            eng.rewind(len(prefix)); eng.feed(extra)
            b = []; eng.gen(4, 0.0, 0, 1.0, b.append)

            eng.reset(); eng.feed(prefix + extra)
            ref = []; eng.gen(4, 0.0, 0, 1.0, ref.append)

            self.assertEqual(b, ref)
        finally:
            eng.close()

    def test_candidates_and_verify(self):
        eng = self._engine()
        try:
            ids = repl.tok.encode("Hello, my name is", add_special_tokens=False)
            eng.reset(); eng.feed(ids)
            ref = []; eng.gen(4, 0.0, 0, 1.0, ref.append)

            eng.reset(); eng.feed(ids)
            pre = eng.candidates(1)[0][0]
            preds = eng.verify(ref)
            self.assertEqual([pre] + preds[:3], ref)
            self.assertEqual(len(preds), len(ref))
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
