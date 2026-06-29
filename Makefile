.PHONY: help install test lint train dashboard clean

help:
	@echo "Available targets:"
	@echo "  install    Install all dependencies"
	@echo "  test       Run the test suite"
	@echo "  lint       Run ruff linter"
	@echo "  train      Run the full training pipeline"
	@echo "  dashboard  Launch the Streamlit dashboard"
	@echo "  clean      Remove cache files and build artefacts"

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v --tb=short

lint:
	ruff check src/ tests/ app/

train:
	python run_pipeline.py

dashboard:
	streamlit run app/dashboard.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -name "*.pyc" -delete
	find . -name "*.pyo" -delete
