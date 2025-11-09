PYTHON := python3
PIP := pip3
export PYTHONPATH := $(PWD)

.PHONY: help train api web up down build clean install-frontend install-backend

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Available targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install-backend: ## Install backend dependencies
	@echo "Installing backend dependencies..."
	$(PIP) install -r requirements.txt

install-frontend: ## Install frontend dependencies
	@echo "Installing frontend dependencies..."
	cd frontend && npm install

install: install-backend install-frontend ## Install all dependencies

train: ## Train the models
	@echo "🚀 Training models..."
	$(PYTHON) -m model.train --config model/config/data_config.yaml --train-config model/config/train_config.yaml

train-skip: ## Evaluate existing models without training
	@echo "⏭️  Skipping training, evaluating existing models..."
	$(PYTHON) -m model.train --config model/config/data_config.yaml --train-config model/config/train_config.yaml --skip-training

api: ## Start the backend API server
	@echo "Starting backend API server..."
	cd backend && $(PYTHON) -m uvicorn main:app --reload --host 0.0.0.0 --port 8000

web: ## Start the frontend development server
	@echo "Starting frontend development server..."
	npm --prefix frontend run dev

up: ## Start all services with Docker Compose
	@echo "Starting services with Docker Compose..."
	docker-compose up --build

down: ## Stop Docker Compose services
	@echo "Stopping Docker Compose services..."
	docker-compose down

build: ## Build the frontend for production
	@echo "Building frontend for production..."
	cd frontend && npm run build

clean: ## Clean build artifacts
	@echo "Cleaning build artifacts..."
	rm -rf frontend/dist
	rm -rf frontend/node_modules
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
