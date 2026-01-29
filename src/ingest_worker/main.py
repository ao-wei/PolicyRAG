from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from ingest_worker.eval.e2e_runner import run_e2e_eval
from ingest_worker.datasets import load_retrieval_dataset
from ingest_worker.eval_retrieval_only import run_retrieval_only
from ingest_worker.pipelines.ingest_dataset_corpus import ingest_dataset_corpus
from ingest_worker.pipelines.ingest import ingest_dir
from ingest_worker.services import milvus_admin

app = typer.Typer(add_completion=False)


@app.command()
def ingest(
    input: Path = typer.Option(Path("data/pdfs"), "--input", help="Input PDF directory"),
    rebuild: bool = typer.Option(False, "--rebuild/--no-rebuild", help="Rebuild collection"),
) -> None:
    """Parse PDFs, chunk, embed, and insert into Milvus."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ingest_dir(input_dir=input, rebuild=rebuild)


@app.command("eval-e2e")
def eval_e2e(
    dataset: str = typer.Option("slard", "--dataset", help="Dataset name"),
    k: int = typer.Option(5, "--k", help="Top-k evidence"),
    max_q: int = typer.Option(200, "--max-q", help="Max questions"),
    out: Path = typer.Option(Path("runs/eval/e2e.json"), "--out", help="Output JSON path"),
) -> None:
    """Run end-to-end evaluation (retrieval + citation only)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    result = run_e2e_eval(dataset=dataset, top_k=k, max_questions=max_q)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"Saved: {out}")


@app.command("ingest-dataset")
def ingest_dataset(
    dataset: str = typer.Option(
        ...,
        "--dataset",
        help="Dataset name (miracl|slard|duretrieval|lecardv2)",
    ),
    collection: str = typer.Option("", "--collection", help="Target Milvus collection"),
    data_path: Path | None = typer.Option(None, "--data-path", help="Local dataset path"),
    max_corpus: int | None = typer.Option(None, "--max-corpus", help="Limit corpus size"),
    limit_corpus: int | None = typer.Option(
        None,
        "--limit-corpus",
        help="Alias for --max-corpus",
        hidden=True,
    ),
    max_queries: int | None = typer.Option(
        None,
        "--max-queries",
        help="Limit queries (debug only; not used for ingest)",
    ),
    split: str = typer.Option("dev", "--split", help="Dataset split (dev|test)"),
    seed: int = typer.Option(42, "--seed", help="Random seed for sampling"),
    retrieval_mode: str = typer.Option(
        "candidates",
        "--retrieval-mode",
        help="Retrieval mode (candidates|ranking_pool)",
    ),
    rebuild: bool = typer.Option(False, "--rebuild/--no-rebuild", help="Rebuild collection before ingest"),
) -> None:
    """Ingest dataset corpus into a Milvus collection."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    target = collection or f"policy_chunks_{dataset}"
    if rebuild:
        logging.getLogger(__name__).info("Rebuilding collection: %s", target)
        milvus_admin.rebuild_collection(target)
    if max_queries:
        logging.getLogger(__name__).info("max_queries=%s ignored for ingest-dataset", max_queries)
    stats = ingest_dataset_corpus(
        dataset=dataset,
        collection=target,
        data_path=data_path,
        retrieval_mode=retrieval_mode,
        split=split,
        seed=seed,
        max_corpus=max_corpus,
        limit_corpus=limit_corpus,
    )
    typer.echo(f"Ingested corpus={stats.inserted}/{stats.total} into {target}")


@app.command("eval-retrieval-only")
def eval_retrieval_only(
    dataset: str = typer.Option(
        ...,
        "--dataset",
        help="Dataset name (miracl|slard|duretrieval|lecardv2)",
    ),
    collection: str = typer.Option("", "--collection", help="Target Milvus collection"),
    data_path: Path | None = typer.Option(None, "--data-path", help="Local dataset path"),
    max_q: int = typer.Option(200, "--max-q", "--max-queries", help="Max queries"),
    max_corpus: int | None = typer.Option(None, "--max-corpus", help="Record corpus sampling (report only)"),
    sim_threshold: float = typer.Option(0.88, "--sim-threshold", help="Embedding similarity threshold"),
    top_failures: int = typer.Option(50, "--top-failures", help="Failure samples to keep"),
    retrieval_mode: str = typer.Option(
        "candidates",
        "--retrieval-mode",
        help="Retrieval mode (candidates|ranking_pool)",
    ),
    split: str = typer.Option("dev", "--split", help="Dataset split (dev|test)"),
    seed: int = typer.Option(42, "--seed", help="Random seed for sampling"),
    k_list: str = typer.Option("5,10,100,200", "--k-list", help="Comma separated k list"),
    strict_recall: bool = typer.Option(False, "--strict-recall/--no-strict-recall", help="Output strict recall@k"),
    out: Path = typer.Option(Path("runs/eval/retrieval_only.json"), "--out", help="Output JSON path"),
) -> None:
    """Run retrieval-only evaluation (no LLM)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    target = collection or f"policy_chunks_{dataset}"
    parsed_k = [int(item) for item in k_list.split(",") if item.strip()]
    if not parsed_k:
        parsed_k = [5, 10, 100, 200]
    parsed_k = sorted({k for k in parsed_k if k > 0})
    # if 5 not in parsed_k:
    #     parsed_k = sorted(parsed_k + [5])
    # if 10 not in parsed_k:
    #     parsed_k = sorted(parsed_k + [10])
    result = run_retrieval_only(
        dataset=dataset,
        collection=target,
        data_path=data_path,
        max_q=max_q,
        sim_threshold=sim_threshold,
        top_failures=top_failures,
        retrieval_mode=retrieval_mode,
        split=split,
        seed=seed,
        k_list=parsed_k,
        strict_recall=strict_recall,
        max_corpus=max_corpus,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"Saved: {out}")


@app.command("debug-dataset")
def debug_dataset(
    dataset: str = typer.Option(..., "--dataset", help="Dataset name"),
    data_path: Path | None = typer.Option(None, "--data-path", help="Local dataset path"),
    retrieval_mode: str = typer.Option(
        "candidates",
        "--retrieval-mode",
        help="Retrieval mode (candidates|ranking_pool)",
    ),
    split: str = typer.Option("dev", "--split", help="Dataset split (dev|test)"),
    n: int = typer.Option(3, "--n", help="Samples to print"),
    max_corpus: int | None = typer.Option(None, "--max-corpus", help="Limit corpus for preview"),
    max_queries: int | None = typer.Option(None, "--max-queries", help="Limit queries for preview"),
) -> None:
    """Print a few corpus/query/qrels samples for quick debugging."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    data = load_retrieval_dataset(dataset, data_path=data_path, retrieval_mode=retrieval_mode, split=split)
    corpus = data.corpus[: max_corpus or len(data.corpus)]
    queries = data.queries[: max_queries or len(data.queries)]

    def _preview(text: str, limit: int = 80) -> str:
        return text if len(text) <= limit else text[:limit]

    typer.echo(f"Corpus samples={min(n, len(corpus))}/{len(corpus)}")
    for idx, item in enumerate(corpus[:n], start=1):
        typer.echo(f"  [{idx}] doc_id={item.doc_id} text={_preview(item.text)}")

    typer.echo(f"Query samples={min(n, len(queries))}/{len(queries)}")
    for idx, item in enumerate(queries[:n], start=1):
        typer.echo(f"  [{idx}] query_id={item.id} text={_preview(item.query)}")

    qrels_items: list[tuple[str, str, float]] = []
    for qid, doc_map in data.qrels.items():
        for doc_id, score in doc_map.items():
            qrels_items.append((qid, doc_id, score))
            if len(qrels_items) >= n:
                break
        if len(qrels_items) >= n:
            break
    typer.echo(f"Qrels samples={len(qrels_items)}")
    for idx, (qid, doc_id, score) in enumerate(qrels_items, start=1):
        typer.echo(f"  [{idx}] query_id={qid} doc_id={doc_id} score={score}")


if __name__ == "__main__":
    app()
