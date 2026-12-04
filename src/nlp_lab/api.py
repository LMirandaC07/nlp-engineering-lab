import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from nlp_lab.agent import SupportAgent
from nlp_lab.cloud_assistant import AssistantUnavailable, create_cloud_assistant
from nlp_lab.config import METRICS_PATH, MODEL_PATH, ROOT
from nlp_lab.retrieval import KnowledgeRetriever
from nlp_lab.security import (
    InMemoryRateLimiter,
    RequestBodyLimitMiddleware,
    SecurityHeadersMiddleware,
)

logger = logging.getLogger(__name__)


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


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)

    @field_validator("content")
    @classmethod
    def reject_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A mensagem não pode conter apenas espaços.")
        return value


class AssistantRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    history: list[ConversationTurn] = Field(default_factory=list, max_length=8)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("O texto não pode conter apenas espaços.")
        return value

    @field_validator("history")
    @classmethod
    def cap_history_size(cls, value: list[ConversationTurn]) -> list[ConversationTurn]:
        if sum(len(turn.content) for turn in value) > 6000:
            raise ValueError("O histórico excede o limite permitido.")
        if len(value) % 2:
            raise ValueError("O histórico precisa conter turnos completos.")
        for index, turn in enumerate(value):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if turn.role != expected_role:
                raise ValueError("O histórico tem uma sequência de papéis inválida.")
        return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    app.state.agent = SupportAgent()
    app.state.retriever = KnowledgeRetriever()
    app.state.cloud_assistant = create_cloud_assistant()
    try:
        rate_limit = max(1, min(int(os.getenv("ASSISTANT_RATE_LIMIT_PER_MINUTE", "10")), 60))
    except ValueError:
        rate_limit = 10
    app.state.assistant_rate_limiter = InMemoryRateLimiter(limit=rate_limit)
    try:
        global_limit = max(1, min(int(os.getenv("ASSISTANT_GLOBAL_RATE_LIMIT_PER_MINUTE", "60")), 600))
    except ValueError:
        global_limit = 60
    app.state.assistant_global_rate_limiter = InMemoryRateLimiter(limit=global_limit)
    yield


IS_PRODUCTION = os.getenv("APP_ENV", "development").strip().lower() == "production"
app = FastAPI(
    title="NLP Engineering Lab",
    version="0.1.0",
    lifespan=lifespan,
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False},
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)
app.add_middleware(RequestBodyLimitMiddleware, max_body_bytes=32 * 1024)
app.add_middleware(SecurityHeadersMiddleware, production=IS_PRODUCTION)


@app.exception_handler(RequestValidationError)
async def safe_validation_error(request: Request, exc: RequestValidationError):
    # The default response can echo submitted values back to the caller.
    logger.info("Rejected invalid request for %s", request.url.path)
    return JSONResponse(status_code=422, content={"detail": "Dados da solicitação inválidos."})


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
    return {"status": "ok", "model_loaded": MODEL_PATH.exists(),
            "assistant_configured": getattr(app.state, "cloud_assistant", None) is not None}


@app.get("/api/assistant/status")
def assistant_status():
    assistant = getattr(app.state, "cloud_assistant", None)
    return {
        "configured": assistant is not None,
        "provider": "Google Gemini" if assistant else None,
        "model": assistant.model if assistant else None,
    }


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


@app.post("/api/assistant")
def hosted_assistant(payload: AssistantRequest, request: Request):
    """Gera respostas no provedor hospedado; a chave fica somente no servidor."""
    assistant = getattr(app.state, "cloud_assistant", None)
    if assistant is None:
        raise HTTPException(
            status_code=503,
            detail="IA ainda não configurada no servidor. Defina GEMINI_API_KEY no ambiente do backend.",
        )

    client_key = request.client.host if request.client else "unknown"
    limiter = app.state.assistant_rate_limiter
    global_limiter = app.state.assistant_global_rate_limiter
    client_allowed, retry_after = limiter.allow(client_key)
    global_allowed, global_retry_after = global_limiter.allow("all")
    if not client_allowed or not global_allowed:
        raise HTTPException(
            status_code=429,
            detail="Muitas mensagens em pouco tempo. Aguarde antes de tentar novamente.",
            headers={"Retry-After": str(max(retry_after, global_retry_after))},
        )

    deterministic = app.state.agent.run(payload.text)
    if deterministic["route"] in {"human_or_emergency", "booking_demo"}:
        return {**deterministic, "provider": "local-policy", "model": None, "latency_ms": 0}

    evidence = app.state.retriever.search(payload.text, top_k=3)
    history = [turn.model_dump() for turn in payload.history]
    try:
        result = assistant.answer(payload.text.strip(), history, evidence)
    except AssistantUnavailable as exc:
        logger.warning("Hosted assistant request failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail=str(exc)) from None

    return {
        **result,
        "provider": "gemini",
        "route": "grounded_generation",
        "action": "retrieve_and_generate",
        "sources": [item["id"] for item in evidence],
        "evidence_found": bool(evidence),
    }


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
