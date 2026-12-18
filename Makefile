# Common tasks. Windows users without make can run the commands directly or use run_app.py.
PY ?= python

.PHONY: help install dev demo paysim app api test lint fmt docker-up docker-model docker-paysim clean

help:            ## list targets
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | sed "s/:.*## / - /"

install:         ## runtime dependencies
	$(PY) -m pip install -r requirements.txt

dev:             ## runtime + test/lint tools and git hooks
	$(PY) -m pip install -r requirements-dev.txt
	pre-commit install

demo:            ## synthetic retail demo: generate -> SQL controls -> ML triage
	$(PY) -m src.pipeline

paysim:          ## PaySim medallion run from dataset/ (~8 min, cached afterwards)
	$(PY) -u -m src.paysim

app:             ## Streamlit console on :8501
	$(PY) -m streamlit run app.py

api:             ## FastAPI service on :8000 (docs at /docs)
	$(PY) -m uvicorn src.api:app --reload --port 8000

test:            ## full pytest suite (fixtures only, no downloads)
	$(PY) -m pytest -q

lint:            ## ruff
	$(PY) -m ruff check .

fmt:             ## apply ruff auto-fixes
	$(PY) -m ruff check . --fix

docker-up:       ## console + API + Ollama in containers
	docker compose up -d --build

docker-model:    ## pull the local model into the Ollama container (once)
	docker compose run --rm ollama-pull

docker-paysim:   ## build the PaySim run inside the container
	docker compose run --rm paysim

clean:           ## caches only (never touches data/ or dataset/)
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
