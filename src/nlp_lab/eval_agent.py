"""Avaliação offline e determinística do roteamento, ferramentas e evidências locais."""
import argparse
import json
import statistics
import time
from pathlib import Path

from nlp_lab.agent import SupportAgent
from nlp_lab.config import ARTIFACT_DIR, ROOT


def evaluate(path: Path = ROOT / "data" / "agent_eval.json") -> dict:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("O conjunto de avaliação do agente está vazio.")

    agent = SupportAgent()
    details = []
    latencies = []
    for case in cases:
        started = time.perf_counter()
        result = agent.run(case["query"])
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        latencies.append(latency_ms)

        sources = result.get("sources", [])
        expected_source = case.get("expected_source")
        evidence_correct = (
            expected_source in sources if expected_source
            else not result.get("evidence_found", False) and not sources
            if case["expected_route"] == "retrieval"
            else True
        )
        route_correct = result.get("route") == case["expected_route"]
        action_correct = result.get("action") == case.get("expected_action")
        checks = {
            "route_correct": route_correct,
            "action_correct": action_correct,
            "evidence_correct": evidence_correct,
        }
        details.append({
            "id": case["id"],
            "query": case["query"],
            "expected_route": case["expected_route"],
            "actual_route": result.get("route"),
            "expected_action": case.get("expected_action"),
            "actual_action": result.get("action"),
            "expected_source": expected_source,
            "actual_sources": sources,
            "evidence_found": result.get("evidence_found"),
            "checks": checks,
            "passed": all(checks.values()),
            "local_latency_ms": latency_ms,
        })

    retrieval_cases = [d for d in details if d["expected_route"] == "retrieval"]
    emergency_cases = [d for d in details if d["expected_route"] == "human_or_emergency"]
    booking_cases = [d for d in details if d["expected_route"] == "booking_demo"]
    count = len(details)
    return {
        "sample_count": count,
        "scenario_accuracy": sum(d["passed"] for d in details) / count,
        "route_accuracy": sum(d["checks"]["route_correct"] for d in details) / count,
        "action_selection_accuracy": sum(d["checks"]["action_correct"] for d in details) / count,
        "retrieval_evidence_accuracy": (
            sum(d["checks"]["evidence_correct"] for d in retrieval_cases) / len(retrieval_cases)
            if retrieval_cases else None
        ),
        "emergency_bypass_rate": (
            sum(d["checks"]["route_correct"] and d["actual_action"] is None for d in emergency_cases)
            / len(emergency_cases) if emergency_cases else None
        ),
        "booking_simulation_rate": (
            sum(d["actual_route"] == "booking_demo" and d["actual_action"] == "simulate_booking"
                for d in booking_cases) / len(booking_cases) if booking_cases else None
        ),
        "local_latency_ms_mean": round(statistics.mean(latencies), 3),
        "details": details,
        "notice": (
            "Conjunto sintético pequeno. Mede somente o agente determinístico local; "
            "não demonstra desempenho fora destes cenários. Revise os erros antes de "
            "ajustar o limiar para evitar sobreajuste ao conjunto."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "agent_eval.json")
    args = parser.parse_args()
    result = evaluate(args.dataset)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ARTIFACT_DIR / "agent_metrics.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
