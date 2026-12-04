import pandas as pd
from fastapi.testclient import TestClient

from nlp_lab.agent import SupportAgent
from nlp_lab.api import app
from nlp_lab.data import load_dataset
from nlp_lab.embedding_retrieval import EmbeddingKnowledgeRetriever
from nlp_lab.eval_agent import evaluate as evaluate_agent
from nlp_lab.eval_retrieval import evaluate
from nlp_lab.retrieval import KnowledgeRetriever


def test_dataset_is_unique_and_stratifiable():
    data = load_dataset("data/intents.csv")
    assert data.text.is_unique
    assert data.label.nunique() == 8
    assert data.groupby("label").size().min() >= 10


def test_dataset_rejects_conflicting_duplicate(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["Oi", "oi"], "label": ["a", "b"]}).to_csv(path, index=False)
    try:
        load_dataset(str(path))
    except ValueError as exc:
        assert "duplicados" in str(exc)
    else:
        raise AssertionError("Esperava rejeição de classes conflitantes")


def test_retrieval_cites_source_or_abstains():
    result = KnowledgeRetriever().answer("a clínica atende em feriados?")
    assert "evidence_found" in result
    if result["evidence_found"]:
        assert result["sources"]


def test_retrieval_evaluation_is_reproducible():
    results = evaluate()
    assert results["sample_count"] == 10
    assert 0.0 <= results["recall_at_3"] <= 1.0
    assert results["abstention_accuracy"] == 1.0
    assert len(results["details"]) == 10


def test_embedding_retriever_accepts_injected_model_without_downloading():
    class FakeModel:
        def embed(self, texts):
            return iter([[1.0, 0.0] for _ in texts])

        def query_embed(self, query):
            return iter([[1.0, 0.0]])

    result = EmbeddingKnowledgeRetriever(model=FakeModel()).search("consulta", top_k=1)
    assert len(result) == 1
    assert result[0]["id"]


def test_agent_evaluation_reports_routes_and_evidence_checks():
    results = evaluate_agent()
    details = {case["id"]: case for case in results["details"]}
    assert results["sample_count"] == 7
    assert results["route_accuracy"] == 1.0
    assert results["action_selection_accuracy"] == 1.0
    assert results["emergency_bypass_rate"] == 1.0
    assert details["price_source"]["checks"]["evidence_correct"] is True
    assert details["unrelated_topic_abstention"]["checks"]["evidence_correct"] is True


def test_agent_escalates_emergency():
    result = SupportAgent().run("meu cachorro está convulsionando", "emergencia")
    assert result["route"] == "human_or_emergency"
    assert result["action"] is None


def test_booking_simulation_returns_a_frontend_answer():
    result = SupportAgent().run("quero agendar uma consulta", "agendamento")
    assert result["route"] == "booking_demo"
    assert result["status"] == "simulated"
    assert "Nenhuma consulta foi marcada" in result["answer"]


def test_api_health_and_validation():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        prediction = client.post("/predict", json={"text": "Quero marcar consulta para meu gato"})
        assert prediction.status_code == 200
        assert prediction.json()["label"] == "agendamento"
        assert "não é probabilidade" in prediction.json()["score_semantics"]
        assert client.post("/agent", json={"text": "marcar consulta"}).status_code == 200
        assert client.post("/agent", json={"text": " "}).status_code == 422


def test_hosted_assistant_reports_missing_server_key(monkeypatch):
    monkeypatch.setattr("nlp_lab.api.create_cloud_assistant", lambda: None)
    with TestClient(app) as client:
        assert client.get("/api/assistant/status").json()["configured"] is False
        response = client.post("/api/assistant", json={"text": "Olá"})
        assert response.status_code == 503
        assert "GEMINI_API_KEY" in response.json()["detail"]


def test_hosted_assistant_uses_server_provider_and_retrieved_context(monkeypatch):
    class FakeCloudAssistant:
        model = "test-model"

        def answer(self, message, history, evidence):
            assert message == "Quais são os horários da clínica?"
            assert history == [{"role": "user", "content": "Oi"}]
            assert evidence and evidence[0]["id"] == "horarios-gerais"
            return {"answer": "A base demonstrativa não informa expediente real.",
                    "model": self.model, "latency_ms": 1.0}

    monkeypatch.setattr("nlp_lab.api.create_cloud_assistant", FakeCloudAssistant)
    with TestClient(app) as client:
        response = client.post("/api/assistant", json={
            "text": "Quais são os horários da clínica?",
            "history": [{"role": "user", "content": "Oi"}],
        })
        assert response.status_code == 200
        payload = response.json()
        assert payload["provider"] == "gemini"
        assert payload["model"] == "test-model"
        assert payload["sources"] == ["horarios-gerais"]
