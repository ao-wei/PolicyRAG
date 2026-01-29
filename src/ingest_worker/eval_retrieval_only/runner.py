from __future__ import annotations

import json
import logging
import random
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ingest_worker.datasets import QueryItem, load_retrieval_dataset
from ingest_worker.eval_retrieval_only.gold_match import GoldMatcher
from ingest_worker.eval_retrieval_only.metrics import compute_hit_mrr, compute_ndcg_at_k, compute_recall_at_k
from ingest_worker.eval_retrieval_only.report import build_failure
from policy_rag_shared.config import settings
from policy_rag_shared.milvus_schema import count_entities
from policy_rag_shared.schemas import Chunk
from rag_api.services import milvus_store, query_normalize, reranker, retriever
from rag_api.services.embedder import embed_query

logger = logging.getLogger(__name__)

TOP_K = 5
SEED = 42


@contextmanager
def _override_collection(collection: str) -> Iterable[None]:
    original = settings.MILVUS_COLLECTION
    settings.MILVUS_COLLECTION = collection
    milvus_store._LOADED = False  # type: ignore[attr-defined]
    milvus_store.reset_bm25_available()
    try:
        yield
    finally:
        settings.MILVUS_COLLECTION = original
        milvus_store._LOADED = False  # type: ignore[attr-defined]


def _sample_queries(queries: list[QueryItem], max_q: int, seed: int) -> list[QueryItem]:
    if max_q <= 0 or len(queries) <= max_q:
        return list(queries)
    sampled = sorted(queries, key=lambda item: str(item.id))
    rng = random.Random(seed)
    rng.shuffle(sampled)
    return sampled[:max_q]


def _score_for_strategy(chunk: Chunk, use_rerank: bool) -> float | None:
    if use_rerank:
        return chunk.rerank_score
    return chunk.rrf_score


def _serialize_failure_results(chunks: list[Chunk], use_rerank: bool) -> list[dict]:
    rows: list[dict] = []
    for idx, chunk in enumerate(chunks, start=1):
        doc_id = chunk.doc_id
        if not doc_id and isinstance(chunk.metadata, dict):
            doc_id = chunk.metadata.get("doc_id")
        rows.append(
            {
                "rank": idx,
                "doc_id": str(doc_id or ""),
                "score": _score_for_strategy(chunk, use_rerank),
                "bm25_score": chunk.bm25_score,
                "dense_score": chunk.dense_score,
                "rrf_score": chunk.rrf_score,
                "rerank_score": chunk.rerank_score,
            }
        )
    return rows


def _dedupe_by_doc_id(chunks: list[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    deduped: list[Chunk] = []
    for chunk in chunks:
        doc_id = chunk.doc_id
        if not doc_id and isinstance(chunk.metadata, dict):
            doc_id = chunk.metadata.get("doc_id")
        if doc_id is None:
            deduped.append(chunk)
            continue
        key = str(doc_id)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(chunk)
    return deduped


def _write_failures_file(
    dataset: str,
    strategy: str,
    retrieval_mode: str,
    failures: list[dict],
    top_failures: int,
) -> Path:
    out_dir = Path("runs/eval") / dataset / retrieval_mode / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"failures_top{top_failures}.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in failures:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


def _evaluate_run(
    queries: list[QueryItem],
    qrels_map: dict[str, dict[str, float]],
    collection: str,
    retrieve_k: int,
    use_bm25: bool,
    use_rerank: bool,
    sim_threshold: float,
    rrf_k: int,
    max_q: int,
    top_failures: int,
    k_list: list[int],
    retrieval_mode: str,
    strict_recall: bool,
) -> tuple[dict, list[dict], dict[str, list[str]]]:
    matcher = GoldMatcher(sim_threshold=sim_threshold)
    failures: list[dict] = []
    failure_records: list[dict] = []
    hit_ranks: list[int | None] = []
    top5_map: dict[str, list[str]] = {}
    bm25_active = use_bm25
    num_skipped = 0
    num_evaluated = 0
    recall_sums: dict[int, float] = {k: 0.0 for k in k_list}
    has_graded = any(score > 1.0 for rels in qrels_map.values() for score in rels.values())
    ndcg_sums: dict[int, float] = {k: 0.0 for k in k_list if k == 10 and has_graded}
    max_k = max(k_list)
    effective_retrieve_k = max(retrieve_k, max_k)
    if effective_retrieve_k > retrieve_k:
        logger.warning("retrieve_k=%s < max_k=%s, using %s", retrieve_k, max_k, effective_retrieve_k)

    with _override_collection(collection):
        for q in queries:
            gold_map = qrels_map.get(q.id, {})
            if not gold_map:
                num_skipped += 1
                continue
            num_evaluated += 1
            normalized = query_normalize.normalize_query(q.query)
            try:
                query_vec = embed_query(normalized)
                candidates = retriever.retrieve_candidates_with_scores(
                    normalized,
                    query_vec,
                    effective_retrieve_k,
                    rrf_k,
                    use_bm25=bm25_active,
                )
            except Exception as exc:
                logger.warning("Retrieval failed for query %s: %s", q.id, exc)
                candidates = []

            bm25_status = milvus_store.bm25_available()
            if bm25_active and bm25_status is False:
                logger.warning("BM25 unavailable, switching to dense-only")
                bm25_active = False
                for chunk in candidates:
                    chunk.bm25_score = None
                    chunk.bm25_rank = None

            filtered_candidates: list[Chunk] = []
            self_match_filtered = False
            for chunk in candidates:
                doc_id = chunk.doc_id
                if not doc_id and isinstance(chunk.metadata, dict):
                    doc_id = chunk.metadata.get("doc_id")
                if doc_id and str(doc_id) == str(q.id):
                    self_match_filtered = True
                    continue
                filtered_candidates.append(chunk)

            top_candidates = filtered_candidates[:max_k]
            if use_rerank:
                reranker.score_candidates(normalized, top_candidates)
                top_candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            top_candidates = _dedupe_by_doc_id(top_candidates)

            first_hit_rank: int | None = None
            for idx, chunk in enumerate(top_candidates, start=1):
                if matcher.match(chunk, gold_map.keys(), q.gold_texts):
                    first_hit_rank = idx
                    break

            hit_ranks.append(first_hit_rank)
            top5_ids: list[str] = []
            for chunk in top_candidates[:TOP_K]:
                doc_id = chunk.doc_id
                if not doc_id and isinstance(chunk.metadata, dict):
                    doc_id = chunk.metadata.get("doc_id")
                top5_ids.append(str(doc_id or ""))
            top5_map[q.id] = top5_ids

            gold_ids = list(gold_map.keys())
            gold_set = set(gold_ids)
            for k in k_list:
                hits_k = 0
                for chunk in top_candidates[:k]:
                    doc_id = chunk.doc_id
                    if not doc_id and isinstance(chunk.metadata, dict):
                        doc_id = chunk.metadata.get("doc_id")
                    if doc_id and str(doc_id) in gold_set:
                        hits_k += 1
                recall_sums[k] += hits_k / max(len(gold_set), 1)

            if 10 in ndcg_sums:
                retrieved_rels: list[float] = []
                for chunk in top_candidates[:10]:
                    doc_id = chunk.doc_id
                    if not doc_id and isinstance(chunk.metadata, dict):
                        doc_id = chunk.metadata.get("doc_id")
                    retrieved_rels.append(float(gold_map.get(str(doc_id), 0.0)))
                ndcg_sums[10] += compute_ndcg_at_k(retrieved_rels, gold_map.values(), 10)

            if first_hit_rank is None and len(failures) < top_failures:
                gold = gold_ids or q.gold_texts
                failures.append(build_failure(q.id, q.query, gold, top_candidates[:TOP_K], first_hit_rank))
                top_results = _serialize_failure_results(top_candidates[:max_k], use_rerank)
                present_ids = {row["doc_id"] for row in top_results if row["doc_id"]}
                missing_gold = [gid for gid in gold_ids if gid not in present_ids]
                miss_reason = "self_match_filtered" if self_match_filtered else "no_hit"
                failure_records.append(
                    {
                        "query_id": q.id,
                        "query_text": q.query,
                        "gold_doc_ids": gold_ids,
                        "top_results": top_results,
                        "missing_gold_doc_ids": missing_gold,
                        "miss_reason": miss_reason,
                    }
                )

    metrics: dict[str, float] = {}
    if 5 in k_list:
        metrics.update(compute_hit_mrr(hit_ranks, top_k=5))
    if 10 in k_list:
        metrics.update(compute_hit_mrr(hit_ranks, top_k=10))
    for k in k_list:
        metrics[f"R@{k}"] = compute_recall_at_k(recall_sums[k], num_evaluated)
        if strict_recall:
            metrics[f"Recall@{k}_strict"] = metrics[f"R@{k}"]
    if 10 in ndcg_sums:
        metrics["nDCG@10"] = compute_recall_at_k(ndcg_sums[10], num_evaluated)
    strategy = f"bm25-{'on' if bm25_active else 'off'}_rk-{retrieve_k}_rerank-{'on' if use_rerank else 'off'}"
    return {
        "dataset": "",
        "collection": collection,
        "strategy": strategy,
        "top_k": TOP_K,
        "bm25_enabled": bm25_active,
        "retrieve_k": retrieve_k,
        "retrieve_k_effective": effective_retrieve_k,
        "use_rerank": use_rerank,
        "rrf_k": rrf_k,
        "sim_threshold": sim_threshold,
        "max_q": max_q,
        "k_list": k_list,
        "retrieval_mode": retrieval_mode,
        "strict_recall": strict_recall,
        "num_queries_evaluated": num_evaluated,
        "num_queries_skipped": num_skipped,
        "metrics": metrics,
        "failures": failures,
    }, failure_records, top5_map


def run_retrieval_only(
    dataset: str,
    collection: str,
    data_path: Path | None,
    max_q: int,
    sim_threshold: float,
    top_failures: int,
    retrieval_mode: str,
    split: str,
    seed: int,
    k_list: list[int],
    strict_recall: bool,
    max_corpus: int | None,
) -> dict:
    logger.info("Loading queries for dataset=%s", dataset)
    data = load_retrieval_dataset(dataset, data_path=data_path, retrieval_mode=retrieval_mode, split=split)
    queries = _sample_queries(data.queries, max_q, seed)
    logger.info("Eval queries=%s (max_q=%s)", len(queries), max_q)
    corpus_size_indexed = 0
    try:
        client = milvus_store._get_client()
        corpus_size_indexed = count_entities(client, collection)
    except Exception as exc:
        logger.warning("Failed to fetch corpus size: %s", exc)

    if dataset.lower() == "lecardv2" and retrieval_mode == "candidates" and corpus_size_indexed and corpus_size_indexed < 50000:
        logger.warning("LeCaRDv2 candidates corpus_size_indexed=%s (<50000)", corpus_size_indexed)
    if retrieval_mode == "ranking_pool":
        logger.warning("ranking_pool mode is not standard retrieval evaluation")

    runs: list[dict] = []
    top5_by_mode: dict[tuple[bool, int, bool], dict[str, list[str]]] = {}
    for bm25 in (True, False):
        for retrieve_k in (50, 80, 120):
            for use_rerank in (False, True):
                run, failure_records, top5_map = _evaluate_run(
                    queries=queries,
                    qrels_map=data.qrels,
                    collection=collection,
                    retrieve_k=retrieve_k,
                    use_bm25=bm25,
                    use_rerank=use_rerank,
                    sim_threshold=sim_threshold,
                    rrf_k=settings.RRF_K,
                    max_q=max_q,
                    top_failures=top_failures,
                    k_list=k_list,
                    retrieval_mode=retrieval_mode,
                    strict_recall=strict_recall,
                )
                run["dataset"] = dataset
                run["timestamp"] = datetime.now(timezone.utc).isoformat()
                run["num_queries_loaded"] = len(data.queries)
                run["corpus_size_chunks"] = corpus_size_indexed
                run["corpus_size_docs"] = len(data.corpus)
                failures_path = _write_failures_file(dataset, run["strategy"], retrieval_mode, failure_records, top_failures)
                run["failures_file"] = str(failures_path)
                run["split"] = split
                run["seed"] = seed
                runs.append(run)
                top5_by_mode[(bm25, retrieve_k, use_rerank)] = top5_map

    sanity: dict[str, float] = {}
    for retrieve_k in (50, 80, 120):
        for use_rerank in (False, True):
            on_map = top5_by_mode.get((True, retrieve_k, use_rerank), {})
            off_map = top5_by_mode.get((False, retrieve_k, use_rerank), {})
            if on_map and off_map:
                same = 0
                total = 0
                for qid, on_ids in on_map.items():
                    off_ids = off_map.get(qid)
                    if off_ids is None:
                        continue
                    total += 1
                    if on_ids == off_ids:
                        same += 1
                if total:
                    ratio = same / total
                    sanity[f"bm25_on_off_same_top5_rk{retrieve_k}_rerank_{use_rerank}"] = ratio
                    if ratio > 0.95:
                        logger.warning("BM25 on/off top5 identical ratio=%.2f (rk=%s rerank=%s)", ratio, retrieve_k, use_rerank)
        for bm25 in (True, False):
            on_map = top5_by_mode.get((bm25, retrieve_k, True), {})
            off_map = top5_by_mode.get((bm25, retrieve_k, False), {})
            if on_map and off_map:
                same = 0
                total = 0
                for qid, on_ids in on_map.items():
                    off_ids = off_map.get(qid)
                    if off_ids is None:
                        continue
                    total += 1
                    if on_ids == off_ids:
                        same += 1
                if total:
                    ratio = same / total
                    sanity[f"rerank_on_off_same_top5_rk{retrieve_k}_bm25_{bm25}"] = ratio
                    if ratio > 0.95:
                        logger.warning("Rerank on/off top5 identical ratio=%.2f (rk=%s bm25=%s)", ratio, retrieve_k, bm25)

    return {
        "dataset": dataset,
        "collection": collection,
        "retrieval_mode": retrieval_mode,
        "num_queries_loaded": len(data.queries),
        "num_queries_evaluated": max((run.get("num_queries_evaluated") or 0) for run in runs) if runs else 0,
        "num_queries_skipped": max((run.get("num_queries_skipped") or 0) for run in runs) if runs else 0,
        "corpus_size_docs": len(data.corpus),
        "corpus_size_chunks": corpus_size_indexed,
        "k_list": k_list,
        "split": split,
        "seed": seed,
        "strict_recall": strict_recall,
        "sampling": {"sampled": len(queries) < len(data.queries), "max_q": max_q, "max_corpus": max_corpus},
        "sanity": sanity,
        "runs": runs,
    }
