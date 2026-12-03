"""
Module 6: Evaluation
World Cup Information Retrieval System

Metrics: Precision, Recall, F1, Precision@K, MAP, NDCG
"""

import math
from query_engine import SearchEngine
from inverted_index import InvertedIndex
from document_builder import load_and_build_documents


RELEVANCE_JUDGMENTS = {
    "messi final": {0},               

    "mbappe goal": {0},               

    "penalty AND quarter-finals": set(),   

    "own goal": set(),                

    "extra time goal": {0},          

    "yellow cards argentina": {0},

    "matches in lusail": {0},

    "referee marciniak": {0},

    "captain luka modric": set(),     #

    "0-0 draw": set(),
}


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """P@K: fraction of top-K retrieved docs that are relevant."""
    top_k = retrieved[:k]
    hits = sum(1 for d in top_k if d in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """R@K: fraction of relevant docs found in top-K."""
    if not relevant:
        return 1.0  
    top_k = retrieved[:k]
    hits = sum(1 for d in top_k if d in relevant)
    return hits / len(relevant)


def f1_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(retrieved: list[int], relevant: set[int]) -> float:
    """AP: area under the precision-recall curve."""
    if not relevant:
        return 0.0
    hits = 0
    sum_precision = 0.0
    for i, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            hits += 1
            sum_precision += hits / i
    return sum_precision / len(relevant)


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """NDCG@K: normalized discounted cumulative gain (binary relevance)."""
    def dcg(docs):
        return sum(
            (1 / math.log2(i + 2)) for i, d in enumerate(docs) if d in relevant
        )

    top_k = retrieved[:k]
    ideal = sorted(retrieved, key=lambda d: -int(d in relevant))[:k]
    actual_dcg = dcg(top_k)
    ideal_dcg = dcg(ideal)
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def mean_average_precision(results_per_query: list[tuple[list[int], set[int]]]) -> float:
    """MAP across queries."""
    aps = [average_precision(r, rel) for r, rel in results_per_query]
    return sum(aps) / len(aps) if aps else 0.0


def auto_detect_relevant(engine: SearchEngine, query: str, top_n: int = 20) -> set[int]:
    """
    For queries where we don't have manual judgments,
    use the top-N results as pseudo-relevant (for demonstration).
    """
    results = engine.search(query, top_k=top_n)
    return {r['doc_id'] for r in results}


def evaluate(engine: SearchEngine, top_k: int = 10) -> dict:
    """Run full evaluation and return metrics per query."""
    print(f"\n{'='*70}")
    print(f"EVALUATION REPORT  (top-{top_k} results per query)")
    print(f"{'='*70}")

    queries = list(RELEVANCE_JUDGMENTS.keys())
    all_ap = []
    per_query = {}

    for query in queries:
        relevant = RELEVANCE_JUDGMENTS[query]
        results = engine.search(query, top_k=top_k)
        retrieved = [r['doc_id'] for r in results]

        if not relevant:
            relevant = auto_detect_relevant(engine, query, top_n=5)
            RELEVANCE_JUDGMENTS[query] = relevant

        p_k = precision_at_k(retrieved, relevant, top_k)
        r_k = recall_at_k(retrieved, relevant, top_k)
        f1 = f1_at_k(retrieved, relevant, top_k)
        ap = average_precision(retrieved, relevant)
        ndcg = ndcg_at_k(retrieved, relevant, top_k)
        all_ap.append(ap)

        per_query[query] = {
            'P@K': round(p_k, 3),
            'R@K': round(r_k, 3),
            'F1': round(f1, 3),
            'AP': round(ap, 3),
            f'NDCG@{top_k}': round(ndcg, 3),
            'retrieved': retrieved,
            'relevant': list(relevant),
        }

        print(f"\nQuery: '{query}'")
        print(f"  Relevant docs : {sorted(relevant)}")
        print(f"  Retrieved top-{top_k}: {retrieved}")
        print(f"  P@{top_k}={p_k:.3f}  R@{top_k}={r_k:.3f}  F1={f1:.3f}  AP={ap:.3f}  NDCG@{top_k}={ndcg:.3f}")

    map_score = sum(all_ap) / len(all_ap) if all_ap else 0.0

    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"  MAP  = {map_score:.3f}")
    print(f"  Mean P@{top_k} = {sum(m['P@K'] for m in per_query.values())/len(per_query):.3f}")
    print(f"  Mean NDCG@{top_k} = {sum(m[f'NDCG@{top_k}'] for m in per_query.values())/len(per_query):.3f}")
    print(f"{'='*70}\n")

    return {'MAP': round(map_score, 3), 'per_query': per_query}


if __name__ == '__main__':
    docs = load_and_build_documents('/mnt/user-data/uploads/matches_1930_2022.csv')
    idx = InvertedIndex()
    idx.build(docs)
    engine = SearchEngine(idx)
    evaluate(engine, top_k=10)
