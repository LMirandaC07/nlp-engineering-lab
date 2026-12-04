import json
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from nlp_lab.agent import SupportAgent
from nlp_lab.config import METRICS_PATH, MODEL_PATH, ROOT


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O texto não pode conter apenas espaços.")
        return value


class AgentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O texto não pode conter apenas espaços.")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    app.state.agent = SupportAgent()
    yield


app = FastAPI(title="NLP Engineering Lab", version="0.1.0", lifespan=lifespan)


@app.get("/api/dashboard")
def dashboard():
    """Resumo de métricas locais para a interface; não calcula métricas em tempo real."""
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metrics = None
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "model", None) is not None,
        "selected_model": metrics.get("selected_model") if metrics else None,
        "test_macro_f1": (metrics.get("classification_report", {}).get("macro avg", {}).get("f1-score")
                          if metrics else None),
        "test_rows": metrics.get("rows_test") if metrics else None,
        "dataset_rows": metrics.get("rows_total") if metrics else None,
        "data_notice": metrics.get("test_set_notice") if metrics else "Treine o modelo para gerar métricas.",
    }


@app.get("/api/comparison")
def comparison():
    """Dados agregados da comparação local para desenhar o gráfico da interface."""
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=404, detail="Métricas ausentes. Execute python -m nlp_lab.train.") from None
    return {"selected_model": metrics.get("selected_model"), "results": metrics.get("results", [])}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict(request: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo ausente. Execute python -m nlp_lab.train.")
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="O texto não pode conter apenas espaços.")
    prediction = str(model.predict([text])[0])
    classifier = model.named_steps["classifier"]
    scores = model.decision_function([text])[0] if hasattr(classifier, "decision_function") else model.predict_proba([text])[0]
    labels = list(model.classes_)
    return {"label": prediction, "scores": {label: float(score) for label, score in zip(labels, scores)},
            "score_semantics": "decision_function (não é probabilidade)" if hasattr(classifier, "decision_function") else "probabilidade estimada"}


@app.post("/agent")
def agent(request: AgentRequest):
    model = getattr(app.state, "model", None)
    intent = str(model.predict([request.text])[0]) if model is not None else None
    return app.state.agent.run(request.text, intent)


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
