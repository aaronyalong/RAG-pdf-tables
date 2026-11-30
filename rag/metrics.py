"""Retrieval metrics, written by hand.

`ranked` is a list of chunk ids, best first. `relevant` is the set of correct chunk ids.
Relevance is binary: a chunk either contains the answer or it does not.
"""
import math


def first_relevant_rank(ranked, relevant):
    """1-based position of the first correct chunk, or None if none was retrieved."""
    return next((i for i, chunk_id in enumerate(ranked, 1) if chunk_id in relevant), None)


def reciprocal_rank(ranked, relevant):
    rank = first_relevant_rank(ranked, relevant)
    return 1 / rank if rank else 0.0


def precision_at_k(ranked, relevant, k):
    """Share of the top k that is correct."""
    return sum(chunk_id in relevant for chunk_id in ranked[:k]) / k


def recall_at_k(ranked, relevant, k):
    """Share of the correct chunks that appear in the top k."""
    return sum(chunk_id in relevant for chunk_id in ranked[:k]) / len(relevant)


def ndcg_at_k(ranked, relevant, k):
    """Discounted gain of the top k, divided by the gain of a perfect ordering."""
    dcg = sum(1 / math.log2(i + 1) for i, chunk_id in enumerate(ranked[:k], 1) if chunk_id in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal
