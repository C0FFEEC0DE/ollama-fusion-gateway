.PHONY: help install install-dev lint format format-check type test test-cov check docker run run-dev demo mock-ollama clean

PYTHON ?= python
VENV_DIR ?= .venv
ENV_FILE ?= .env
CONFIG_FILE ?= config.yaml
DEMO_ENV_FILE ?= .env.demo

help:
	@echo "Available targets:"
	@echo "  install      install runtime dependencies"
	@echo "  install-dev  install development dependencies"
	@echo "  venv         create a local virtual environment"
	@echo "  lint         run ruff linter"
	@echo "  format       run ruff formatter"
	@echo "  format-check run ruff formatter in check mode"
	@echo "  type         run mypy type checker"
	@echo "  test         run pytest"
	@echo "  test-cov     run pytest with 100% coverage gate"
	@echo "  check        run lint + format check + type + test-cov"
	@echo "  run          run the gateway in production mode (requires .env)"
	@echo "  run-dev      run the gateway with auto-reload (requires .env)"
	@echo "  mock-ollama  run the local mock Ollama server (terminal 1)"
	@echo "  demo         run the gateway against the mock Ollama (terminal 2)"
	@echo "  docker       build Docker image"
	@echo "  docker-run   build and run the gateway in Docker"
	@echo "  clean        remove cache and build artifacts"

venv:
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip

install: venv
	$(VENV_DIR)/bin/pip install -r requirements.txt

install-dev: venv
	$(VENV_DIR)/bin/pip install -r requirements-dev.txt

lint:
	ruff check ollama_fusion_gateway tests

format:
	ruff format ollama_fusion_gateway tests

format-check:
	ruff format --check ollama_fusion_gateway tests

type:
	mypy ollama_fusion_gateway tests --strict

test:
	pytest -q

test-cov:
	pytest -q --cov=ollama_fusion_gateway --cov-report=term-missing --cov-fail-under=100

check: lint format-check type test-cov

run:
	if [ ! -f $(ENV_FILE) ]; then echo "Missing $(ENV_FILE). Copy from .env.example first."; exit 1; fi
	./run.sh

run-dev:
	if [ ! -f $(ENV_FILE) ]; then echo "Missing $(ENV_FILE). Copy from .env.example first."; exit 1; fi
	GATEWAY_RELOAD=1 ./run.sh

mock-ollama:
	$(PYTHON) mock_ollama.py 9999

demo:
	if [ -f $(ENV_FILE) ]; then cp $(ENV_FILE) $(ENV_FILE).user.bak; fi
	cp $(DEMO_ENV_FILE) $(ENV_FILE)
	@echo "Demo environment prepared. Run 'make mock-ollama' in another terminal, then:"
	@echo "  $(PYTHON) -m uvicorn ollama_fusion_gateway.main:app --host 0.0.0.0 --port 8000"
	@echo "After demo, restore your env with: mv $(ENV_FILE).user.bak $(ENV_FILE)"

docker:
	docker build . -t ollama-fusion-gateway:latest

docker-run: docker
	docker run -d --name ollama-fusion-gateway -p 8000:8000 --env-file $(ENV_FILE) -v ./$(CONFIG_FILE):/app/$(CONFIG_FILE):ro ollama-fusion-gateway:latest

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name '*.egg-info' -exec rm -rf {} +
	rm -f .coverage
