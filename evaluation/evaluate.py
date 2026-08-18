import json
from pathlib import Path

from retrieval.search_engine import SearchEngine

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    reciprocal_rank,
    average_precision,
)


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SURROGATE_FILE = (
    PROJECT_ROOT
    / "data"
    / "textual_surrogates.txt"
)

JUDGMENTS_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "relevance_judgments.json"
)

RESULTS_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "results.json"
)



# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

TOP_K = 5

MODELS = [
    "vsm",
    "bm25",
    "lm",
]



# ---------------------------------------------------------
# Load relevance judgments
# ---------------------------------------------------------

with open(
    JUDGMENTS_FILE,
    "r",
    encoding="utf-8"
) as file:

    judgments = json.load(file)


# Convert lists to sets for fast lookup.
relevance = {
    query: set(images)
    for query, images in judgments.items()
}


# ---------------------------------------------------------
# Initialize search engine
# ---------------------------------------------------------

engine = SearchEngine(
    SURROGATE_FILE
)


# ---------------------------------------------------------
# Evaluate
# ---------------------------------------------------------

all_results = {}


for model in MODELS:

    print("\n")
    print("=" * 70)
    print(f"MODEL: {model.upper()}")
    print("=" * 70)

    model_results = []

    for query, relevant in relevance.items():

        results = engine.search(
            query,
            top_k=TOP_K,
            model=model
        )

        retrieved = [
            result["image_path"]
            for result in results
        ]

        precision = precision_at_k(
            retrieved,
            relevant,
            TOP_K
        )

        recall = recall_at_k(
            retrieved,
            relevant,
            TOP_K
        )

        f1 = f1_at_k(
            retrieved,
            relevant,
            TOP_K
        )

        rr = reciprocal_rank(
            retrieved,
            relevant
        )

        ap = average_precision(
            retrieved,
            relevant
        )

        model_results.append(
            {
                "query": query,
                "precision_at_5": precision,
                "recall_at_5": recall,
                "f1_at_5": f1,
                "reciprocal_rank": rr,
                "average_precision": ap,
            }
        )

        print(
            f"\nQuery: {query}"
        )

        print(
            f"Precision@5: {precision:.4f}"
        )

        print(
            f"Recall@5:    {recall:.4f}"
        )

        print(
            f"F1@5:        {f1:.4f}"
        )

        print(
            f"RR:          {rr:.4f}"
        )

        print(
            f"AP:          {ap:.4f}"
        )

    all_results[model] = model_results


# ---------------------------------------------------------
# Calculate model averages
# ---------------------------------------------------------

print("\n")
print("=" * 70)
print("OVERALL MODEL COMPARISON")
print("=" * 70)

for model, results in all_results.items():

    map_score = sum(
        result["average_precision"]
        for result in results
    ) / len(results)

    mean_precision = sum(
        result["precision_at_5"]
        for result in results
    ) / len(results)

    mean_recall = sum(
        result["recall_at_5"]
        for result in results
    ) / len(results)

    mean_f1 = sum(
        result["f1_at_5"]
        for result in results
    ) / len(results)

    mrr = sum(
        result["reciprocal_rank"]
        for result in results
    ) / len(results)

    print(f"\n{model.upper()}")

    print(
        f"Precision@5 : {mean_precision:.4f}"
    )

    print(
        f"Recall@5    : {mean_recall:.4f}"
    )

    print(
        f"F1@5        : {mean_f1:.4f}"
    )

    print(
        f"MAP         : {map_score:.4f}"
    )

    print(
        f"MRR         : {mrr:.4f}"
    )

# ---------------------------------------------------------
# Save results
# ---------------------------------------------------------

with open(
    RESULTS_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_results,
        file,
        indent=4
    )

print("\n")
print(
    f"Evaluation results saved to: {RESULTS_FILE}"
)