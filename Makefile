# qwen-coder — единая точка входа.
# Модели/веса в git не входят: сначала `make install` и `make export` (или ./install.sh --with-model ...).

PY      := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
MODEL   ?= qwen3b-int8
CTX     ?= 4096
HOST    ?= 127.0.0.1
PORT    ?= 8787
API_KEY ?=
ARGS    ?=
QUANT   ?= int4
MODEL_ID?= Qwen/Qwen2.5-Coder-1.5B-Instruct
TAG     ?= $(QUANT)_local
CFG     ?=

.PHONY: help install deps build serve qc export test test-engine test-unit test-integration verify clean

help:
	@echo "qwen-coder make targets:"
	@echo "  make install                 # install.sh: venv + deps + build + ссылка qc"
	@echo "  make deps                    # только venv + requirements.txt"
	@echo "  make build                   # собрать bin/engine"
	@echo "  make serve [MODEL=.. CTX=.. HOST=.. PORT=.. API_KEY=..]"
	@echo "  make qc MODEL=.. ARGS='\"запрос\"'"
	@echo "  make export MODEL_ID=.. QUANT=int4|int8 TAG=.. [CFG=config_3b.json]"
	@echo "  make test                    # sanity движка + unit + integration"
	@echo "  make test-unit               # только unit-тесты (без модели)"
	@echo "  make test-integration        # тесты движка/сервера (нужна модель)"
	@echo "  make verify MODEL=..         # полная проверка полезности (tsc + поведение)"
	@echo "  make clean                   # удалить bin/, build/, .venv, __pycache__"

install:
	./install.sh

deps:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

build:
	./build.sh

serve:
	QC_API_KEY=$(API_KEY) QC_PORT=$(PORT) $(PY) tools/openai_server.py \
	  --model $(MODEL) --ctx $(CTX) --host $(HOST)

qc:
	./qc -m $(MODEL) $(ARGS)

export:
	$(PY) tools/export_$(QUANT).py --model-id $(MODEL_ID) --tag $(TAG) $(if $(CFG),--cfg $(CFG),)

test: test-engine test-unit test-integration

test-unit:
	$(PY) -m unittest discover -s tests -p 'test_unit_*.py' -v

test-integration:
	$(PY) -m unittest discover -s tests -p 'test_integration_*.py' -v

test-engine:
	@if [ ! -f bin/engine ]; then echo "bin/engine отсутствует — запустите 'make build'"; exit 1; fi
	@if [ ! -f models/model_int8.bin ]; then echo "models/model_int8.bin отсутствует — сделайте 'make export QUANT=int8'"; exit 1; fi
	@ENG_DIR=models ./bin/engine 9707 13 --man manifest_int8.json --bin model_int8.bin --ctx 2048 > /tmp/qc_test.log 2>&1; \
	 if grep -q "ARGMAX 358" /tmp/qc_test.log; then echo "engine sanity OK"; \
	 else echo "engine sanity FAILED"; cat /tmp/qc_test.log; exit 1; fi

verify:
	$(PY) tests/verify_model.py --model $(MODEL) --attempts 2 --temp 0.4

clean:
	rm -rf bin build .venv __pycache__ tools/__pycache__ tests/__pycache__ models/.cache
