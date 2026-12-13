# Развёртывание и удалённый доступ

## Важно про платформы
- **Движок `bin/engine` — только macOS/Metal.** На Linux он не соберётся (нет Metal).
- Поэтому «сервер с моделью» — это **Mac** (iMac/Mac mini), а **titan-crm** может быть на
  Linux‑сервере. Они общаются по HTTP (OpenAI‑совместимый контракт).
- `systemd` в этой схеме относится к CRM (Linux). Для движка — **launchd** (macOS).
  Порт движка на другие API (Vulkan/CUDA) — вне рамок проекта.

---

## 1. macOS: сервис через launchd

`~/Library/LaunchAgents/com.local.qwen-server.plist`:
```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.local.qwen-server</string>
  <key>ProgramArguments</key><array>
    <string>/Users/youarex/mps-lab/qwen-coder/.venv/bin/python</string>
    <string>/Users/youarex/mps-lab/qwen-coder/tools/openai_server.py</string>
    <string>--model</string><string>qwen3b-int8</string>
    <string>--ctx</string><string>4096</string>
    <string>--host</string><string>0.0.0.0</string>
  </array>
  <key>EnvironmentVariables</key><dict>
    <key>QC_API_KEY</key><string>CHANGE_ME</string>
    <key>QC_PORT</key><string>8787</string>
  </dict>
  <key>WorkingDirectory</key><string>/Users/youarex/mps-lab/qwen-coder</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/tmp/qwen-server.log</string>
  <key>StandardErrorPath</key><string>/tmp/qwen-server.err</string>
</dict></plist>
```
```bash
launchctl unload ~/Library/LaunchAgents/com.local.qwen-server.plist 2>/dev/null || true
launchctl load  ~/Library/LaunchAgents/com.local.qwen-server.plist
tail -f /tmp/qwen-server.log
```
Чтобы Mac не засыпал: `caffeinate -s` в отдельном терминале/агенте либо `pmset`-настройки.
Для доступа по сети `--host 0.0.0.0`; без TLS/прокси наружу не выставлять (см. §3).

---

## 2. Сеть: Tailscale (рекомендуется)

Разные машины, разные сети — проще всего Tailscale (WireGuard, приватная сеть):
```bash
# на Mac (движок) и на Linux (CRM)
brew install tailscale || curl -fsSL https://tailscale.com/install.sh | sh
tailscale up
tailscale status        # видно имя/IP
```
- Сервер: `--host 0.0.0.0` (firewall разрешает только tailnet) **или** конкретный tailscale‑IP.
- В CRM: `baseUrl = http://<tailscale-name-or-ip>:8787/v1`.
- Можно поднять HTTPS поверх tailnet: `tailscale serve --bg 8787` (даст TLS‑адрес `*.ts.net`),
  тогда `baseUrl = https://<name>.<tailnet>.ts.net/v1`.

SSH‑туннель (без изменения bind):
```bash
ssh -N -L 8787:127.0.0.1:8787 user@mac-host
# в CRM: baseUrl=http://127.0.0.1:8787/v1  (считается локальным)
```

---

## 3. Reverse‑proxy с TLS (если доступ шире tailnet)

Caddy на Mac (авто‑TLS), впереди нашего сервера на `127.0.0.1:8787`:
```
# Caddyfile
qwen.example.com {
    reverse_proxy 127.0.0.1:8787
}
```
```bash
brew install caddy
caddy run --config Caddyfile
```
Токен всё равно обязателен на нашем сервере (`--api-key`). Nginx‑аналог:
`proxy_pass http://127.0.0.1:8787;` + `proxy_buffering off;` для SSE.

Не публикуйте `8787` в интернет напрямую. Firewall:
- Linux/CRM: разрешить только tailnet/нужный IP (`ufw allow from <ip> to any port 8787`).
- macOS: включённый Application Firewall, либо bind на tailnet‑IP вместо `0.0.0.0`.

---

## 4. Проверка и эксплуатация

Healthcheck (с машины CRM):
```bash
curl http://<host>:8787/v1/models -H "Authorization: Bearer $QC_API_KEY"
```
Ожидается `{"object":"list","data":[{"id":"qwen3b-int8",...}]}`.

Обновление:
```bash
cd /Users/youarex/mps-lab/qwen-coder
git pull
./build.sh
launchctl kickstart -k gui/$(id -u)/com.local.qwen-server   # перезапуск агента
```

Требования к CRM:
- `ai_internet_access=true`, если `baseUrl` не `127.0.0.1`;
- `timeoutMs` ≥ 300000 (3B может отвечать десятки секунд);
- `apikey` непустой (иначе CRM уйдёт в mock).

---

## 5. Ограничения и безопасность (чек‑лист)
- [ ] Токен задан (`QC_API_KEY` / `--api-key`), не равен примеру.
- [ ] `8787` не открыт в интернет; доступ только через tailnet/VPN/proxy+TLS.
- [ ] Один GPU → запросы сериализуются; для >1–3 пользователей — очередь/таймауты.
- [ ] Веса и `.venv` не в git; обновление — `git pull` + `./build.sh`.
- [ ] Логи: `/tmp/qwen-server.log` (launchd) или `journalctl` (если обёрнуто systemd).
- [ ] Токен ротируется при компрометации; CRM‑настройки обновляются синхронно.

## 6. Про systemd (для CRM, не для движка)
На Linux‑сервере CRM живёт под своим systemd‑юнитом (он уже есть в репозитории titan-crm).
Наш `openai_server.py` на Linux не запустится (нужен Metal). Если позже понадобится
Linux‑инференс — это отдельный бэкенд (Vulkan/CUDA), а не текущий движок.
