import io
import os
import sys
import unittest
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import server_utils as su  # noqa: E402


class TestSanitize(unittest.TestCase):
    def test_roles_and_content_parts(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": "drop"},
            {"role": "user", "content": [{"text": "a"}, {"text": "b"}]},
            {"role": "assistant", "content": "   "},
            {"role": "assistant", "content": "ok"},
        ]
        self.assertEqual(su.sanitize(msgs), [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "ab"},
            {"role": "assistant", "content": "ok"},
        ])

    def test_empty_falls_back_to_ping(self):
        self.assertEqual(su.sanitize([]), [{"role": "user", "content": "ping"}])


class TestExtractText(unittest.TestCase):
    def test_plain_utf8(self):
        self.assertEqual(su.extract_text("a.txt", "привет".encode()), "привет")

    def test_latin1_fallback(self):
        self.assertEqual(su.extract_text("a.txt", b"\xffabc"), "ÿabc")

    def test_binary_rejected(self):
        with self.assertRaises(ValueError):
            su.extract_text("a.bin", b"\x00\x01")

    def test_docx(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", "<w:p>Hello</w:p><w:p>World</w:p>")
        self.assertEqual(su.extract_text("a.docx", buf.getvalue()), "Hello\nWorld\n")


class TestTools(unittest.TestCase):
    def test_prompt_contains_tool_and_force(self):
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "weather",
            "parameters": {"type": "object", "properties": {}}}}]
        p = su.tools_prompt(tools, "required")
        self.assertIn("get_weather", p)
        self.assertIn("must call at least one tool", p)
        p2 = su.tools_prompt(tools, {"type": "function", "function": {"name": "get_weather"}})
        self.assertIn("must call the tool named 'get_weather'", p2)

    def test_parse_wrapped(self):
        calls, content = su.parse_tool_calls(
            {"tool_calls": [{"name": "f", "arguments": {"x": 1}}]}, "cid")
        self.assertIsNone(content)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "f")
        self.assertEqual(calls[0]["function"]["arguments"], '{"x": 1}')
        self.assertEqual(calls[0]["id"], "call_cid_0")

    def test_parse_single_and_content(self):
        calls, content = su.parse_tool_calls({"name": "f", "arguments": "{}", "content": "hi"}, "c")
        self.assertEqual(calls[0]["function"]["name"], "f")
        self.assertEqual(content, "hi")

    def test_parse_garbage(self):
        self.assertEqual(su.parse_tool_calls(None, "c"), ([], None))
        self.assertEqual(su.parse_tool_calls({}, "c"), ([], None))


if __name__ == "__main__":
    unittest.main()
