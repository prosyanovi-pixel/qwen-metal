"""Чистые утилиты сервера: извлечение текста, sanitize, tools-схемы.

Не импортирует движок/токенизатор — удобно для unit-тестов.
"""
import json
import os


def extract_text(name, data):
    """Извлечь текст из загруженного файла: pdf (pypdf), docx (zip), иначе — текст."""
    ext = os.path.splitext(str(name))[1].lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except Exception:
            raise ValueError("PDF: не установлен pypdf (pip install pypdf)")
        import io as _io
        try:
            reader = PdfReader(_io.BytesIO(data))
            parts = [(pg.extract_text() or "") for pg in reader.pages]
            return "\n".join(parts)
        except Exception as e:
            raise ValueError(f"PDF не читается: {e}")
    if ext == ".docx":
        import io as _io
        import zipfile
        import re as _re
        try:
            with zipfile.ZipFile(_io.BytesIO(data)) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            xml = _re.sub(r"</w:p>", "\n", xml)
            return _re.sub(r"<[^>]+>", "", xml)
        except Exception as e:
            raise ValueError(f"DOCX не читается: {e}")
    try:
        txt = data.decode("utf-8")
    except UnicodeDecodeError:
        try:
            txt = data.decode("latin-1")
        except Exception:
            raise ValueError("Бинарный файл (не текст)")
    if "\x00" in txt:
        raise ValueError("Бинарный файл (не текст)")
    return txt


def sanitize(messages):
    """Оставить только system/user/assistant с текстовым content."""
    out = []
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant"):
            continue
        if isinstance(content, list):
            content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
        if not isinstance(content, str):
            continue
        if role == "assistant" and not content.strip():
            continue
        out.append({"role": role, "content": content})
    return out or [{"role": "user", "content": "ping"}]


TOOL_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["name", "arguments"],
            },
        },
        "content": {"type": "string"},
    },
    "additionalProperties": False,
}


def tools_prompt(tools, tool_choice=None):
    specs = []
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        specs.append({"name": fn.get("name"), "description": fn.get("description", ""),
                      "parameters": fn.get("parameters", {"type": "object", "properties": {}})})
    forced = None
    if isinstance(tool_choice, dict):
        forced = (tool_choice.get("function") or {}).get("name")
    elif isinstance(tool_choice, str) and tool_choice not in ("auto", "none", "required"):
        forced = tool_choice
    lines = [
        "You can call tools. Respond with ONLY valid JSON, no markdown fences.",
        'To call tools: {"tool_calls":[{"name":"<tool>","arguments":{...}}]}',
        'If no tool is needed: {"content":"<answer>"}',
        "Available tools (JSON): " + json.dumps(specs, ensure_ascii=False),
    ]
    if forced:
        lines.append(f"You must call the tool named {forced!r}.")
    elif tool_choice == "required":
        lines.append("You must call at least one tool.")
    return "\n".join(lines)


def parse_tool_calls(obj, cid):
    """Возвращает (tool_calls, content) в формате OpenAI."""
    if not isinstance(obj, dict):
        return [], None
    raw = obj.get("tool_calls")
    if raw is None and "name" in obj and "arguments" in obj:
        raw = [obj]
    calls = []
    for i, c in enumerate(raw or []):
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) else c
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments", {})
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        elif not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append({"id": f"call_{cid}_{i}", "type": "function",
                      "function": {"name": name, "arguments": args}})
    content = obj.get("content")
    return calls, content if isinstance(content, str) else None
