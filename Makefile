# RiskLens developer entrypoints
PY ?= .venv/bin/python
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
endif

.PHONY: install up down test unit lint type train score load clean

install:
	$(PY) -m pip install -e ".[ml,dev,load,dashboard,db]"

up: ## Full stack via Docker Compose
	docker compose -f infra/docker-compose.yml up --build

down:
	docker compose -f infra/docker-compose.yml down -v

test: lint type unit ## Lint, type-check, unit tests with coverage
unit:
	$(PY) -m pytest -m "not integration" --cov --cov-report=term-missing

lint:
	$(PY) -m ruff check services ml audit tests
type:
	$(PY) -m mypy services ml audit --ignore-missing-imports

train: ## Train the fraud model on synthetic data
	$(PY) -m ml.train --source synthetic --output models/

score: ## Run the API locally (sqlite + fakeredis fallbacks for dev)
	$(PY) -m uvicorn services.api.app.main:app --port 8000

load: ## Locust headless run at 1000 users/s against localhost:8000
	$(PY) -m locust -f tests/load/locustfile.py --headless -u 200 -r 50 -t 60s \
	  --host http://localhost:8000

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov dist *.egg-info
