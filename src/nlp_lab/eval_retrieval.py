import argparse
import json
from pathlib import Path

from nlp_lab.config import ARTIFACT_DIR, KNOWLEDGE_PATH, ROOT
from nlp_lab.retrieval import KnowledgeRetriever


def evaluate(path: Path = ROOT / "data" / "retrieval_eval.json", top_k: int = 3,
             retriever=None, method: str = "tfidf") -> dict:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("O conjunto de avaliação da recuperação está vazio.")
    retriever = retriever or KnowledgeRetriever(KNOWLEDGE_PATH)
    reciprocal_ranks, recall_1, recall_k, correct_cases, abstention_correct, details = [], [], [], [], [], []
    for case in cases:
        results = retriever.search(case["query"], top_k=top_k)
        ids = [item["id"] for item in results]
        relevant = case["relevant_document"]
        expected_abstention = relevant is None
        actual_abstention = not ids
        if expected_abstention:
            case_correct = actual_abstention
            abstention_correct.append(float(case_correct))
            rank = None
        else:
            rank = ids.index(relevant) + 1 if relevant in ids else None
            reciprocal_ranks.append(1 / rank if rank else 0.0)
            recall_1.append(float(rank == 1))
            recall_k.append(float(rank is not None))
            case_correct = bool(ids and ids[0] == relevant)
        correct_cases.append(float(case_correct))
        details.append({
            "query": case["query"],
            "relevant_document": relevant,
            "retrieved": ids,
            "selected_document": ids[0] if ids else None,
            "relevant_rank": rank,
            "expected_abstention": expected_abstention,
            "actual_abstention": actual_abstention,
            "correct": case_correct,
        })
    n = len(cases)
    relevant_count = len(recall_1)
    return {
        "sample_count": n,
        "relevant_query_count": relevant_count,
        "expected_abstention_count": len(abstention_correct),
        "case_accuracy": sum(correct_cases) / n,
        "recall_at_1": sum(recall_1) / relevant_count if relevant_count else None,
        f"recall_at_{top_k}": sum(recall_k) / relevant_count if relevant_count else None,
        "mrr_at_k": sum(reciprocal_ranks) / relevant_count if relevant_count else None,
        "abstention_accuracy": (
            sum(abstention_correct) / len(abstention_correct) if abstention_correct else None
        ),
        "coverage": sum(not item["actual_abstention"] for item in details) / n,
        "top_k": top_k,
        "dataset": path.name,
        "method": method,
        "model": getattr(retriever, "model_name", None),
        "threshold": getattr(retriever, "threshold", None),
        "details": details,
        "notice": (
            "Conjunto sintético pequeno. Mede recuperação, seleção de fonte e abstinência; "
            "não demonstra generalização para dados reais. "
            "Ajustes devem usar retrieval_dev.json; retrieval_eval.json é holdout sintético."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking", action="store_true", help="Registra métricas no MLflow local")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "retrieval_eval.json")
    parser.add_argument("--output", type=Path, default=ARTIFACT_DIR / "retrieval_metrics.json")
    parser.add_argument("--method", choices=("tfidf", "embeddings"), default="tfidf")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()
    if args.method == "embeddings":
        from nlp_lab.embedding_retrieval import EmbeddingKnowledgeRetriever
        options = {"path": KNOWLEDGE_PATH}
        if args.threshold is not None:
            options["threshold"] = args.threshold
        retriever = EmbeddingKnowledgeRetriever(**options)
    else:
        options = {"path": KNOWLEDGE_PATH}
        if args.threshold is not None:
            options["threshold"] = args.threshold
        retriever = KnowledgeRetriever(**options)
    result = evaluate(args.dataset, retriever=retriever, method=args.method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_path = args.output
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.tracking:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').resolve().as_posix()}")
        mlflow.set_experiment("nlp-engineering-lab")
        with mlflow.start_run(run_name=f"{args.method}-retrieval-evaluation"):
            mlflow.log_params({"method": args.method, "model": result["model"],
                               "threshold": result["threshold"], "top_k": result["top_k"],
                               "sample_count": result["sample_count"], "dataset": result["dataset"]})
            mlflow.log_metrics({key: value for key, value in result.items()
                                if isinstance(value, (int, float)) and key != "top_k"})
            mlflow.log_artifact(str(output_path))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
