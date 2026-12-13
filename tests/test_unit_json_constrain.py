import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import json_constrain as jc  # noqa: E402


class TestJsonPrefix(unittest.TestCase):
    def test_accepts_valid_prefixes(self):
        for s in ["", " ", "{", "[", '{"a"', '{"a":', '{"a":1', '{"a":1}',
                  '[1,2', '[true, null, "x"', '"abc', '"\\u12', "tru", "fals", "nul",
                  "12", "-", "12.3e", "12.3e+", '{"a": [1, {"b": 2' ]:
            self.assertTrue(jc.is_json_prefix(s), s)

    def test_rejects_invalid(self):
        for s in ["x", "01", "[1,]", '{"a":}', '{"a":1,}', '"\\q"', "truefalse",
                  "{}{}", '"unterminated\n', '{"a" 1}', "[1 2]"]:
            self.assertFalse(jc.is_json_prefix(s), s)


class TestRepair(unittest.TestCase):
    def test_repair_structures(self):
        self.assertEqual(jc.parse_complete(jc.repair_json('{"a": 1')), {"a": 1})
        self.assertEqual(jc.parse_complete(jc.repair_json('[1,2')), [1, 2])
        self.assertEqual(jc.parse_complete(jc.repair_json('{"a": "x')), {"a": "x"})
        self.assertEqual(jc.parse_complete(jc.repair_json('{"a": 1,')), {"a": 1})
        self.assertEqual(jc.parse_complete(jc.repair_json('{"a": 12e')), {"a": 12})


class TestSchema(unittest.TestCase):
    def test_type_required_items(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "age"],
            "additionalProperties": False,
        }
        self.assertTrue(jc.schema_ok({"name": "A", "age": 1, "tags": ["x"]}, schema))
        self.assertFalse(jc.schema_ok({"name": "A"}, schema))
        self.assertFalse(jc.schema_ok({"name": "A", "age": "1"}, schema))
        self.assertFalse(jc.schema_ok({"name": "A", "age": 1, "extra": 1}, schema))
        self.assertFalse(jc.schema_ok({"name": "A", "age": 1, "tags": [1]}, schema))

    def test_enum_and_oneof(self):
        self.assertTrue(jc.schema_ok("a", {"enum": ["a", "b"]}))
        self.assertFalse(jc.schema_ok("c", {"enum": ["a", "b"]}))
        self.assertTrue(jc.schema_ok(1, {"oneOf": [{"type": "integer"}, {"type": "string"}]}))
        self.assertFalse(jc.schema_ok(True, {"oneOf": [{"type": "integer"}, {"type": "string"}]}))


if __name__ == "__main__":
    unittest.main()


class _FakeTok:
    all_special_ids = set()

    def __init__(self, id2s):
        self.id2s = dict(id2s)
        self.s2id = {v: k for k, v in self.id2s.items()}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.id2s[i] for i in ids)

    def encode(self, s, add_special_tokens=False):
        return [self.s2id[c] for c in s]


class _FakeEngine:
    """Отдаёт скрипт по одному символу; невалидный токен всегда выше по логиту."""

    def __init__(self, script, bad_id):
        self.script = list(script)
        self.bad_id = bad_id
        self.pos = 0
        self.fed = []

    def candidates(self, n):
        if self.pos >= len(self.script):
            return []
        return [(self.bad_id, 10.0), (self.script[self.pos], 9.0)]

    def push(self, tid):
        assert tid == self.script[self.pos], (tid, self.script[self.pos])
        self.pos += 1

    def feed(self, ids):
        self.fed.extend(ids)


class TestConstrainedLoop(unittest.TestCase):
    def test_skips_invalid_and_builds_json(self):
        chars = {"{": 1, "}": 2, '"': 3, "a": 4, ":": 5, " ": 6, "1": 7, "\x01": 8}
        tok = _FakeTok({v: k for k, v in chars.items()})
        script = [chars[c] for c in '{"a": 1}']
        eng = _FakeEngine(script, chars["\x01"])
        text, ids = jc.constrained_json(eng, tok, 50)
        self.assertEqual(jc.parse_complete(text), {"a": 1})
        self.assertEqual(ids, script)

    def test_repairs_incomplete_object(self):
        chars = {"{": 1, "}": 2, '"': 3, "a": 4, ":": 5, " ": 6, "1": 7, "\x01": 8}
        tok = _FakeTok({v: k for k, v in chars.items()})
        script = [chars[c] for c in '{"a": 1']
        eng = _FakeEngine(script, chars["\x01"])
        text, ids = jc.constrained_json(eng, tok, 50)
        self.assertEqual(jc.parse_complete(text), {"a": 1})
        self.assertTrue(ids[:len(script)] == script)
        self.assertGreater(len(ids), len(script))
