import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

BIN = os.path.join(ROOT, "bin", "engine")
MODEL = "qwen1.5b-int8"
HAVE = (os.path.exists(BIN) and
        os.path.exists(os.path.join(ROOT, "models", "manifest_int8.json")) and
        os.path.exists(os.path.join(ROOT, "models", "model_int8.bin")))


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _server_key():
    try:
        with open(os.path.join(ROOT, "models", "server.json"), encoding="utf-8") as f:
            return (json.load(f) or {}).get("api_key") or ""
    except Exception:
        return ""


@unittest.skipUnless(HAVE, "нужны bin/engine и qwen1.5b-int8")
class TestServerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.proc = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "tools", "openai_server.py"),
             "--model", MODEL, "--ctx", "1024", "--port", str(cls.port)],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + 90
        ready = False
        while time.time() < deadline:
            line = cls.proc.stdout.readline()
            if not line:
                break
            if "ready:" in line:
                ready = True
                break
        if not ready:
            cls.proc.terminate()
            raise RuntimeError("server did not become ready")
        cls.headers = {"Content-Type": "application/json"}
        key = _server_key()
        if key:
            cls.headers["Authorization"] = f"Bearer {key}"

    @classmethod
    def tearDownClass(cls):
        try:
            cls.proc.terminate()
            cls.proc.wait(timeout=5)
        except Exception:
            try:
                cls.proc.kill()
            except Exception:
                pass
        for f in (cls.proc.stdin, cls.proc.stdout):
            try:
                if f:
                    f.close()
            except Exception:
                pass

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers=self.headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    def _get(self, path):
        req = urllib.request.Request(self.base + path, headers=self.headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()

    def test_unload_and_reload(self):
        data = self._post("/api/unload", {})
        self.assertTrue(data["unloaded"])
        self.assertFalse(data["loaded"])
        st = json.loads(self._get("/api/status"))
        self.assertFalse(st["loaded"])
        data = self._post("/api/load", {})
        self.assertTrue(data["loaded"])

    def test_ui_and_models(self):
        html = self._get("/").decode("utf-8", "ignore")
        self.assertIn("<html", html.lower())
        data = json.loads(self._get("/v1/models"))
        self.assertIn(MODEL, [m["id"] for m in data["data"]])

    def test_tokenize(self):
        data = self._post("/v1/tokenize", {"messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(data["ctx"], 1024)
        self.assertGreater(data["tokens_raw"], 0)
        self.assertLessEqual(data["tokens_effective"], data["limit"])

    def test_json_response_format(self):
        data = self._post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return JSON with name Alice and age 30"}],
            "response_format": {"type": "json_object"},
            "max_tokens": 60,
            "temperature": 0,
        })
        content = data["choices"][0]["message"]["content"]
        obj = json.loads(content)
        self.assertIsInstance(obj, dict)

    def test_json_schema(self):
        schema = {"type": "object",
                  "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                  "required": ["name", "age"]}
        data = self._post("/v1/chat/completions", {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return a user object for Alice, age 30"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "user", "schema": schema}},
            "max_tokens": 60,
            "temperature": 0,
        })
        obj = json.loads(data["choices"][0]["message"]["content"])
        self.assertIn("name", obj)
        self.assertIn("age", obj)


if __name__ == "__main__":
    unittest.main()
