"""JSON-constrained decoding для локального движка.

Идея: движок отдаёт top-N логитов (`CAND`), клиент оставляет только те токены,
которые сохраняют строку префиксом корректного JSON, и продвигает выбранный
токен (`PUSH`). Это даёт синтаксически валидный JSON без грамматик в C++.
"""
import json
import math
import random

WS = " \t\r\n"
HEX = "0123456789abcdefABCDEF"
ESCAPES = '"\\/bfnrt'


class _Invalid(Exception):
    pass


class _Parser:
    def __init__(self, s):
        self.s = s
        self.i = 0

    def eof(self):
        return self.i >= len(self.s)

    def ws(self):
        while not self.eof() and self.s[self.i] in WS:
            self.i += 1

    def parse(self):
        self.ws()
        self.value()
        self.ws()
        if not self.eof():
            raise _Invalid()

    def value(self):
        self.ws()
        if self.eof():
            return
        c = self.s[self.i]
        if c == '"':
            self.string()
        elif c == '{':
            self.obj()
        elif c == '[':
            self.arr()
        elif c == '-' or c.isdigit():
            self.num()
        elif c == 't':
            self.lit("true")
        elif c == 'f':
            self.lit("false")
        elif c == 'n':
            self.lit("null")
        else:
            raise _Invalid()

    def string(self):
        self.i += 1  # opening quote
        while not self.eof():
            c = self.s[self.i]
            if c == '"':
                self.i += 1
                return
            if c == '\\':
                self.i += 1
                if self.eof():
                    return
                e = self.s[self.i]
                self.i += 1
                if e == 'u':
                    for _ in range(4):
                        if self.eof():
                            return
                        if self.s[self.i] not in HEX:
                            raise _Invalid()
                        self.i += 1
                elif e in ESCAPES:
                    pass
                else:
                    raise _Invalid()
            else:
                if ord(c) < 0x20:
                    raise _Invalid()
                self.i += 1

    def lit(self, word):
        for ch in word:
            if self.eof():
                return
            if self.s[self.i] != ch:
                raise _Invalid()
            self.i += 1

    def num(self):
        if not self.eof() and self.s[self.i] == '-':
            self.i += 1
        if self.eof():
            return
        if self.s[self.i] == '0':
            self.i += 1
        elif self.s[self.i] in "123456789":
            while not self.eof() and self.s[self.i].isdigit():
                self.i += 1
        else:
            raise _Invalid()
        if not self.eof() and self.s[self.i] == '.':
            self.i += 1
            if self.eof():
                return
            if not self.s[self.i].isdigit():
                raise _Invalid()
            while not self.eof() and self.s[self.i].isdigit():
                self.i += 1
        if not self.eof() and self.s[self.i] in "eE":
            self.i += 1
            if self.eof():
                return
            if self.s[self.i] in "+-":
                self.i += 1
                if self.eof():
                    return
            if not self.s[self.i].isdigit():
                raise _Invalid()
            while not self.eof() and self.s[self.i].isdigit():
                self.i += 1

    def obj(self):
        self.i += 1  # {
        self.ws()
        if self.eof():
            return
        if self.s[self.i] == '}':
            self.i += 1
            return
        while True:
            self.ws()
            if self.eof():
                return
            if self.s[self.i] != '"':
                raise _Invalid()
            self.string()
            self.ws()
            if self.eof():
                return
            if self.s[self.i] != ':':
                raise _Invalid()
            self.i += 1
            self.value()
            self.ws()
            if self.eof():
                return
            if self.s[self.i] == ',':
                self.i += 1
                continue
            if self.s[self.i] == '}':
                self.i += 1
                return
            raise _Invalid()

    def arr(self):
        self.i += 1  # [
        self.ws()
        if self.eof():
            return
        if self.s[self.i] == ']':
            self.i += 1
            return
        while True:
            self.value()
            self.ws()
            if self.eof():
                return
            if self.s[self.i] == ',':
                self.i += 1
                continue
            if self.s[self.i] == ']':
                self.i += 1
                return
            raise _Invalid()


def is_json_prefix(s):
    """True, если s — префикс хотя бы одной корректной JSON-строки."""
    try:
        _Parser(s).parse()
        return True
    except _Invalid:
        return False


def parse_complete(s):
    try:
        return json.loads(s)
    except Exception:
        return None


def repair_json(s):
    """Грубо достраивает незакрытые строки/массивы/объекты."""
    stack = []
    in_str = False
    esc = False
    for c in s:
        if in_str:
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in '{[':
                stack.append(c)
            elif c in '}]':
                if stack:
                    stack.pop()
    out = s
    if in_str:
        out += '"'
    while True:
        out = out.rstrip()
        if out.endswith(','):
            out = out[:-1]
            continue
        if out.endswith(':'):
            out = out[:-1]
            continue
        if out and out[-1] in "+-.eE" and not out.endswith('"'):
            out = out[:-1]
            continue
        break
    pending = list(stack)
    for ch in reversed(pending):
        out += '}' if ch == '{' else ']'
    return out


def _type_ok(v, t):
    if t == 'object':
        return isinstance(v, dict)
    if t == 'array':
        return isinstance(v, list)
    if t == 'string':
        return isinstance(v, str)
    if t == 'integer':
        return isinstance(v, int) and not isinstance(v, bool)
    if t == 'number':
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == 'boolean':
        return isinstance(v, bool)
    if t == 'null':
        return v is None
    return True


def schema_ok(value, schema):
    """Минимальная проверка JSON Schema (type/required/properties/items/enum/oneOf/anyOf)."""
    if not schema:
        return True
    if not isinstance(schema, dict):
        return True
    if 'oneOf' in schema:
        return sum(1 for s in schema['oneOf'] if schema_ok(value, s)) == 1
    if 'anyOf' in schema:
        return any(schema_ok(value, s) for s in schema['anyOf'])
    if 'allOf' in schema:
        return all(schema_ok(value, s) for s in schema['allOf'])
    if 'enum' in schema and value not in schema['enum']:
        return False
    t = schema.get('type')
    if t:
        if isinstance(t, list):
            if not any(_type_ok(value, x) for x in t):
                return False
        elif not _type_ok(value, t):
            return False
    if isinstance(value, dict):
        for req in schema.get('required') or []:
            if req not in value:
                return False
        props = schema.get('properties') or {}
        for k, v in value.items():
            if k in props:
                if not schema_ok(v, props[k]):
                    return False
            elif schema.get('additionalProperties') is False:
                return False
    if isinstance(value, list) and 'items' in schema:
        for v in value:
            if not schema_ok(v, schema['items']):
                return False
    return True


def decode_token(tok, tid):
    try:
        if tid in getattr(tok, "all_special_ids", ()):
            return ""
        return tok.decode([tid], skip_special_tokens=True)
    except Exception:
        return ""


def _choose(valid, temperature):
    if temperature <= 0 or len(valid) == 1:
        return valid[0]
    mx = max(lg for _, lg, _ in valid)
    weights = [math.exp((lg - mx) / max(temperature, 1e-3)) for _, lg, _ in valid]
    return random.choices(valid, weights=weights, k=1)[0]


def constrained_json(eng, tok, max_tokens, temperature=0.0, top_n=256,
                     on_delta=None, prefix=""):
    """Генерирует валидный JSON, начиная с prefix. Возвращает (текст, token_ids)."""
    text = prefix
    ids = []
    n = max(8, int(top_n))
    for _ in range(max_tokens):
        if text.strip() and parse_complete(text) is not None:
            break
        valid = []
        while True:
            cands = eng.candidates(n)
            for tid, lg in cands:
                frag = decode_token(tok, tid)
                if not frag:
                    continue
                if is_json_prefix(text + frag):
                    valid.append((tid, lg, frag))
            if valid or n >= 2048:
                break
            n = min(2048, n * 4)
        if not valid:
            break
        tid, _lg, frag = _choose(valid, temperature)
        eng.push(tid)
        ids.append(tid)
        text += frag
        if on_delta is not None:
            on_delta(frag)
    if parse_complete(text) is None:
        fixed = repair_json(text)
        # досылаем "ремонтные" символы как дельту, чтобы стрим совпал с итогом
        suffix = fixed[len(text):] if fixed.startswith(text) else ""
        if suffix:
            rid = tok.encode(suffix, add_special_tokens=False)
            eng.feed(rid)
            ids.extend(rid)
            if on_delta is not None:
                on_delta(suffix)
        text = fixed
    return text, ids
