import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "results.json"
)


with open(
    RESULTS_FILE,
    "r",
    encoding="utf-8"
) as file:

    results = json.load(file)


print()
print("=" * 75)
print("AIVISTA RETRIEVAL MODEL COMPARISON")
print("=" * 75)

print(
    f"{'Model':<15}"
    f"{'P@5':>10}"
    f"{'R@5':>10}"
    f"{'F1@5':>10}"
    f"{'MAP':>10}"
    f"{'MRR':>10}"
)

print("-" * 75)


for model, query_results in results.items():

    precision = sum(
        result["precision_at_5"]
        for result in query_results
    ) / len(query_results)

    recall = sum(
        result["recall_at_5"]
        for result in query_results
    ) / len(query_results)

    f1 = sum(
        result["f1_at_5"]
        for result in query_results
    ) / len(query_results)

    map_score = sum(
        result["average_precision"]
        for result in query_results
    ) / len(query_results)

    mrr = sum(
        result["reciprocal_rank"]
        for result in query_results
    ) / len(query_results)

    print(
        f"{model.upper():<15}"
        f"{precision:>10.4f}"
        f"{recall:>10.4f}"
        f"{f1:>10.4f}"
        f"{map_score:>10.4f}"
        f"{mrr:>10.4f}"
    )