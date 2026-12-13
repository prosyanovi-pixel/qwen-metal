# Архитектура движка

`src/engine.mm` — Objective‑C++ host‑код; Metal‑ядра вынесены в `src/kernels.metal`.
На сборке `build.sh` генерирует `build/kernels_msl.h` (raw string) и собирает движок с `-Ibuild`.
на C++/ObjC++. Веса грузятся в **один** `MTLBuffer` (private), MSL компилируется в рантайме
(`newLibraryWithSource`).

## Форматы и раскладка
- **fp16**: `model_fp16.bin` + `manifest.json` (`dtype: float16|int8|int4`).
- **int8**: per‑row симметрично (`scale = max|row|/127`), отдельный тензор `<name>.scale`.
- **int4**: групповая симметричная квантизация, размер группы берётся из `config_*.json` (`group`, по умолчанию 64; для 3B/4B рекомендуется 32); 2 ниббла/байт,
  `q∈[-7,7]`, scale — float32 на (row, group).
- Манифест: список `{name, offset, nbytes, shape, dtype}`; смещения выровнены по 256.

Имена тензоров Qwen2.5: `model.embed_tokens.weight`, `model.layers.<l>.self_attn.{q,k,v,o}_proj.weight`,
`...mlp.{gate,up,down}_proj.weight`, нормвеса. `lm_head.weight` используется для логитов,
если он не связан с эмбеддингами (иначе — `embed_tokens`).

## Ядра (MSL)
- `embed` / `embed_i8` / `embed_i4` — эмбеддинг токена.
- `rmsnorm` (+ `_batch`) — RMSNorm.
- `gemv` / `gemv_i8` / `gemv_i4` — матрица‑вектор (генерация), по строке на warp (RP=8).
  int4‑gemv читает 8 колонок на lane (2×`half4` + 4 байта).
- `gemm_i8` / `gemm_i4` — батчевый prefill, тайл 32×32, 16×16 потоков, микротайл 2×2.
- `gemm_i8_4` / `gemm_i4_4` — тайл 32×32, 8×8 потоков, **микротайл 4×4** (prefill, по умолчанию).
- `rope` / `rope_batch` — RoPE.
- `kv_store` / `kv_store_batch` — запись KV‑кэша (fp16); `*_i8` — int8 + per‑token/head scales (`--kv-int8`).
- `attention` / `attention_batch` — attention (online softmax, 32 lane на голову).
- `attention_split` + `attention_combine` — **split‑K** attention: частичные `(m,l,acc)` по
  сегментам KV, затем объединение (для длинного контекста).
- `silu_mul`, `vadd` — активация и residual.

## Поток одного токена (генерация)
1. `embed` → `x`.
2. Для каждого слоя: `rmsnorm(x)` → `xb`; `q/k/v = gemv`; `rope(q), rope(k)`;
   `kv_store(k,v,pos)`; `attention` (split‑K) → `attn`; `o_proj` в `tmp`; `x += tmp`;
   `rmsnorm(x)`; `gate/up = gemv`; `silu_mul(gate,up)`; `down_proj`; `x += tmp`.
3. Финальный `rmsnorm`; логиты через `gemv` по `VOCAB`.

Все операции слоя кодируются в **один command buffer**, синхронизация — раз на токен.
Генерация memory‑bound: время ≈ (размер весов)/полоса.

## Батчевый prefill
- До `MAXP=512` токенов за проход (более長 промпты — чанками).
- `embed_batch`, `rmsnorm_batch`, `gemm` (4×4), `rope_batch`, `kv_store_batch`,
  `attention_batch`; финальные логиты — для последнего токена.
- Prefill ≈ линеен по числу токенов (доминирует gemm), внимание не главный тормоз.

## Память и ограничения
- Один буфер весов: на Intel‑Mac `maxBufferLength ≈ 3.209 ГБ`, рабочий набор ≈ 4.278 ГБ.
- KV‑кэш: `NL × ctx × NKV × HD × 2` байт на K и на V (fp16) или `× 1` + float‑scales при `--kv-int8`.
- `MAXP` и буферы prefill зафиксированы; `--ctx` влияет на размер KV.
- `head_dim` жёстко 128 (layout `lane, lane+32, +64, +96`).

## Флаги движка
`--man f --bin f --cfg f --ctx N --gen N --temp T --topk K --topp P`
`--repl` (протокол для `repl.py`), `--batchprefill`, `--splits N` (split‑K),
`--gemm2` (откат prefill‑gemm к 2×2), `--kv-int8` (int8 KV‑кэш).

### Qwen3
Поддержаны `q_norm`/`k_norm` (RMSNorm по `head_dim` до RoPE), отсутствие bias у QKV
(`NOBIAS`) и случай `heads*head_dim != hidden` (q_proj/o_proj считаются по `NH*HD`).
`theta`/`eps`/`group` читаются из config.

### REPL‑протокол (`--repl`)
`ADD`, `PREFILL`, `GEN`, `RESET`, `REWIND <pos>` (prefix caching),
`CAND <n>` (top‑n логитов без продвижения), `PUSH <id>` (продвинуть токен),
`VERIFY <ids...>` (батч + argmax по каждой позиции для speculative decoding).

## Проверки
- Быстрая: `./bin/engine 9707 13 --man ... --bin ... --cfg ...` → `ARGMAX 358`.
- Полная полезность: `tests/verify_model.py`.
