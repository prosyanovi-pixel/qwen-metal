# Объективные результаты проверки моделей

Метод: `tests/verify_model.py` — генерация класса BST → извлечение кода →
`npx tsc --noEmit --strict` → поведенческий тест на node.
`useful = tsc OK И поведенческий тест PASS`. Несколько попыток (temp 0.4), берётся лучшая.

Поведенческий тест: insert 5,3,7,2,4,6,8 → inorder `[2,3,4,5,6,7,8]`;
search(4)=true, search(9)=false; delete(4) → `[2,3,5,6,7,8]`; height()=3.

## Сводка
| модель | размер | gen tok/s | tsc | поведение | useful |
|---|---|---|---|---|---|
| qwen1.5b-int8 | 1.5 ГБ | ~72 | OK (лучш.) | PASS | ✅ |
| qwen1.5b-int4 | 0.87 ГБ | ~69 | OK | PASS | ✅ |
| qwen3b-int8 | 3.09 ГБ | ~35 | OK | PASS | ✅ |
| qwen3b-int4 | 1.74 ГБ | ~40 | FAIL | ERROR | ❌ |

## Детали по моделям

### qwen1.5b-int8
- attempt0: tsc=FAIL (3 ошибки), behave=FAIL
- attempt1: tsc=OK, behave=PASS, gen=705 → **useful=True**

### qwen1.5b-int4
- attempt0: tsc=OK, PASS, gen=686
- attempt1: tsc=OK, PASS, gen=633 → **useful=True**

### qwen3b-int8
- attempt0: tsc=OK, PASS, gen=754
- attempt1: tsc=OK, PASS, gen=721 → **useful=True**

### qwen3b-int4
- attempt0/1/2: tsc=FAIL (1 ошибка `'}' expected`), meth=4 (нет `height`), gen 504/670/582 → **useful=False**
- Также отдельный простой промпт (greedy): обрыв в `inOrderTraversal` (`this._inOrder...`).
- **Причина:** групповая int4-квантизация G=64 слишком груба для 3B. При int8 та же модель 3B проходит.
- Т.е. проблема квантизации, а не архитектуры/движка.

## Вывод
- Для качества на этом железе: **qwen3b-int8** (3.09 ГБ, ~35 tok/s).
- Для скорости: **qwen1.5b-int4** (~69 tok/s) / **qwen1.5b-int8** (~72 tok/s) — оба useful.
- **3B-int4** — только для скорости, не для сложных задач.

Сырые ответы/код/логи: `tests/results/<model>/`.
