.PHONY: install train eval-retrieval eval-agent serve test mlflow
install:
	python -m pip install -e ".[dev]"
train:
	python -m nlp_lab.train
eval-retrieval:
	python -m nlp_lab.eval_retrieval
eval-agent:
	python -m nlp_lab.eval_agent
serve:
	uvicorn nlp_lab.api:app --reload
test:
	pytest
mlflow:
	mlflow ui --backend-store-uri ./mlruns
