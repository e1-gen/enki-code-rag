"""ENKI CLI: index, graph queries, retrieval, grounding, memory, temporal, evals."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, cast

from enki.core.models import EdgeType, NodeKind
from enki.graph.build import build_index, default_db_path, repo_context
from enki.graph.store import GraphStore


def _open_store(repo_path: str, db_path: str | None) -> tuple[GraphStore, Path]:
    path = Path(repo_path)
    db = Path(db_path) if db_path else default_db_path(path)
    return GraphStore(db), db


def cmd_index(args: argparse.Namespace) -> int:
    repo = repo_context(args.repo)
    store, db = _open_store(args.repo, args.db)
    skip_raw = getattr(args, "skip_dirs", "")
    skip = tuple(d for d in str(skip_raw).split(",") if d) if skip_raw else ()
    if getattr(args, "edges_only", False):
        from enki.graph.build import IndexBuilder

        print("edges-only mode: re-extract (no DB writes) + rebuild edges")
        builder = IndexBuilder(store, repo, extra_skip=skip)
        t0 = time.monotonic()
        builder.build_edges_parallel(processes=getattr(args, "processes", 1))
        store._conn.commit()
        stats = builder.stats
        elapsed = time.monotonic() - t0
        print(
            f"edges built in {elapsed:.2f}s: {stats.edges} edges "
            f"(parsed={stats.files_parsed} errors={stats.errors})"
        )
    elif not getattr(args, "units_only", False):
        t0 = time.monotonic()
        stats = build_index(store, repo, skip_dirs=skip, processes=getattr(args, "processes", 1))
        elapsed = time.monotonic() - t0
        print(
            f"indexed {repo.path} @ {repo.commit_sha[:12]} ({repo.branch}) "
            f"in {elapsed:.2f}s"
        )
        print(
            f"files_parsed={stats.files_parsed} symbols={stats.symbols} edges={stats.edges} "
            f"errors={stats.errors}"
        )
    else:
        print("units-only mode: nodes/edges kept from previous index run")
    if not getattr(args, 'no_units', False):
        from enki.graph.build import build_units
        from enki.index.bm25 import Bm25Index
        from enki.index.embeddings import FastEmbedProvider
        from enki.index.vector_store import VectorStore

        bm25 = Bm25Index(store._conn)
        embedder = (
            FastEmbedProvider(
                model_name=getattr(args, "embed_model", "sentence-transformers/all-MiniLM-L6-v2"),
                cache_dir=getattr(args, "embed_cache", None),
                cuda=getattr(args, "embed_cuda", False),
            )
            if not getattr(args, "no_vectors", False)
            else None
        )
        vectors = VectorStore(store._conn, dim=embedder.dim) if embedder is not None else None
        t1 = time.monotonic()
        n = build_units(
            store, repo, bm25, vectors, embedder,
            enable_semantic=not getattr(args, 'no_vectors', False),
            skip_dirs=skip,
        )
        print(
            f"units={n} bm25_units={bm25.count()} "
            f"vectors={vectors.count() if vectors is not None else 0} "
            f"({time.monotonic() - t1:.2f}s)"
        )
    print(f"db: {db} ({db.stat().st_size // 1024} KiB)")
    store.close()
    return 0


def cmd_rebuild(args: argparse.Namespace) -> int:
    path = Path(args.repo)
    db = Path(args.db) if args.db else default_db_path(path)
    if db.exists():
        db.unlink()
        for suffix in ("-wal", "-shm"):
            extra = Path(str(db) + suffix)
            if extra.exists():
                extra.unlink()
    return int(cmd_index(args))


def _print_symbol(row: dict[str, object]) -> None:
    kind = NodeKind(row["kind"]).value
    print(
        f"{cast(str, row['node_id'])[:12]}  {kind:10s} {row['fqname']:50s} "
        f"{row['language']:6s} {row['file_path']} {row['span']}"
    )


def cmd_find_symbol(args: argparse.Namespace) -> int:
    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    rows = store.find_symbols(args.name, repo_id=repo_id) or store.find_by_fqname(
        args.name, repo_id=repo_id
    )
    if not rows:
        print(f"no symbol found for {args.name!r}")
        store.close()
        return 1
    for row in rows:
        _print_symbol(row)
    store.close()
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    store, _ = _open_store(args.repo, args.db)
    rows = store.search_symbols(args.query, repo_id=repo_context(args.repo).repo_id)
    if not rows:
        print(f"no matches for {args.query!r}")
        store.close()
        return 1
    for row in rows:
        _print_symbol(row)
    store.close()
    return 0


def _resolve_symbol(store: GraphStore, repo_id: str, name: str) -> dict[str, object] | None:
    rows = store.find_symbols(name, repo_id=repo_id) or store.find_by_fqname(name, repo_id=repo_id)
    if not rows:
        return None
    if len(rows) > 1:
        print(f"ambiguous: {len(rows)} matches, using first:")
        for r in rows:
            _print_symbol(r)
    return rows[0]


def cmd_callers(args: argparse.Namespace) -> int:
    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    sym = _resolve_symbol(store, repo_id, args.symbol)
    if sym is None:
        print(f"symbol {args.symbol!r} not found")
        store.close()
        return 1
    edges = store.callers_of(cast(str, sym["node_id"]), repo_id)
    if not edges:
        print(f"no callers for {args.symbol}")
    for e in edges:
        print(
            f"  {e['src_fqname']:45s} ({e['src_file']}) "
            f"conf={e['confidence']:.2f} prov={e['provenance_type']} "
            f"method={e['method']} @{e['evidence_file']}:{json.loads(cast(str, e['evidence_span']))['start_line']}"
        )
    store.close()
    return 0


def cmd_callees(args: argparse.Namespace) -> int:
    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    sym = _resolve_symbol(store, repo_id, args.symbol)
    if sym is None:
        print(f"symbol {args.symbol!r} not found")
        store.close()
        return 1
    edges = store.callees_of(cast(str, sym["node_id"]), repo_id)
    if not edges:
        print(f"no callees for {args.symbol}")
    for e in edges:
        print(
            f"  -> {e['dst_fqname']:45s} ({e['dst_file']}) "
            f"conf={e['confidence']:.2f} prov={e['provenance_type']} "
            f"method={e['method']} @{e['evidence_file']}:{json.loads(cast(str, e['evidence_span']))['start_line']}"
        )
    store.close()
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    store, db = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    print(f"repo_id: {repo_id}")
    print(f"db: {db} ({db.stat().st_size // 1024} KiB)")
    print(f"nodes: {store.count_nodes(repo_id)}")
    print(f"edges: {store.count_edges(repo_id)}")
    for et in EdgeType:
        if et.value in ("DEFINES", "CONTAINS", "IMPORTS", "INCLUDES", "CALLS", "INHERITS", "OVERRIDES"):
            n = len(store.edges_of_type(et, repo_id))
            print(f"  {et.value}: {n}")
    store.close()
    return 0


def _retrieval_stack(args: argparse.Namespace) -> tuple[GraphStore, str, Any, Any, Any, Any]:
    from enki.index.bm25 import Bm25Index
    from enki.index.embeddings import FastEmbedProvider
    from enki.index.vector_store import VectorStore

    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    bm25 = Bm25Index(store._conn)
    try:
        row = store._conn.execute(
            "SELECT value FROM index_meta WHERE key = 'embed_model'"
        ).fetchone()
        model = str(row[0]) if row else "sentence-transformers/all-MiniLM-L6-v2"
        dim_row = store._conn.execute(
            "SELECT value FROM index_meta WHERE key = 'embed_dim'"
        ).fetchone()
        embedder: Any = FastEmbedProvider(
            model_name=model,
            cache_dir=getattr(args, "embed_cache", None),
            cuda=getattr(args, "embed_cuda", False),
        )
        vectors: Any = VectorStore(store._conn, dim=int(dim_row[0]) if dim_row else embedder.dim)
        if vectors.count() == 0:
            print("WARN: no vectors in index — run `enki index` (semantic disabled)", file=sys.stderr)
            vectors, embedder = None, None
    except Exception:  # noqa: BLE001 - model load failure degrades gracefully
        vectors, embedder = None, None

    raw_config = getattr(args, "config", None)
    config_path = Path(str(raw_config)) if raw_config else None
    if config_path is None or not config_path.exists():
        config_path = Path(__file__).resolve().parent.parent / "configs" / "retrieval" / "v1.yaml"
    config = _load_config(config_path)
    return store, repo_id, bm25, vectors, embedder, config


def _load_config(path: Path) -> Any:
    import yaml

    from enki.retrieval.fusion import RetrievalConfig

    try:
        data = yaml.safe_load(path.read_text()) or {}
    except Exception:  # noqa: BLE001 - fall back to defaults
        return RetrievalConfig()
    return RetrievalConfig(
        version=int(data.get("version", 1)),
        rrf_k=float(data.get("rrf_k", 60.0)),
        channel_limits=dict(data.get("channel_limits", {})),
        max_results=int(data.get("max_results", 20)),
        semantic_max_distance=float(data.get("semantic_max_distance", 1.2)),
        bm25_min_score=float(data.get("bm25_min_score", 1.0)),
        channel_weights=dict(data.get("channel_weights", {})),
    )


def cmd_search_code(args: argparse.Namespace) -> int:
    from enki.observability.trace import TraceStore
    from enki.retrieval.search import HybridSearcher

    store, repo_id, bm25, vectors, embedder, config = _retrieval_stack(args)
    traces = TraceStore()
    searcher = HybridSearcher(
        store, bm25, vectors, embedder, repo_id, config=config, traces=traces
    )
    results = searcher.search(args.query, task_class=args.task_class)
    traces.close()
    if not results:
        print(f"no results for {args.query!r}")
        store.close()
        return 1
    cls = args.task_class or "auto"
    print(f"query={args.query!r} class={cls} results={len(results)}")
    for r in results[: args.k]:
        print(
            f"  {r.score:6.3f} {r.kind:10s} {r.fqname:45s} ({r.file_path}) "
            f"via={','.join(r.sources)}"
        )
    store.close()
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    from enki.evals.dataset import build_dataset_from_repo, load_dataset, resolve_ground_truth
    from enki.evals.metrics import evaluate_ranking
    from enki.retrieval.search import HybridSearcher

    if not args.generate and not args.dataset:
        print("error: --dataset is required unless --generate is used", file=sys.stderr)
        return 2
    store, repo_id, bm25, vectors, embedder, config = _retrieval_stack(args)
    searcher = HybridSearcher(store, bm25, vectors, embedder, repo_id, config=config)

    if args.generate:
        n = build_dataset_from_repo(store, repo_id, Path(args.generate), n_symbol_queries=args.n)
        print(f"generated dataset: {args.generate} ({n} queries, src=repo-fact)")
        store.close()
        return 0

    dataset, unresolved = resolve_ground_truth(load_dataset(Path(args.dataset)), store, repo_id)
    if unresolved:
        print(f"WARN: unresolved ground truth ({len(unresolved)}): {unresolved[:5]}")
    print(f"dataset: {args.dataset} ({len(dataset)} queries)")

    def run_hybrid(q: str) -> list[dict[str, object]]:
        return [{"unit_id": r.unit_id} for r in searcher.search(q)]

    def run_bm25(q: str) -> list[dict[str, object]]:
        return cast(list[dict[str, object]], bm25.search(q, limit=50))

    def run_semantic(q: str) -> list[dict[str, object]]:
        if vectors is None or embedder is None:
            return []
        return cast(list[dict[str, object]], vectors.search(embedder.embed_one(q), limit=50))

    for name, fn in (("bm25", run_bm25), ("semantic", run_semantic), ("hybrid", run_hybrid)):
        m = evaluate_ranking(dataset, fn)
        print(
            f"{name:9s} MRR={m.mrr:.3f} "
            f"R@5={m.recall_at_k.get(5, 0):.3f} R@10={m.recall_at_k.get(10, 0):.3f} "
            f"P@5={m.precision_at_k.get(5, 0):.3f} HIT@1={m.hit_rate_at_k.get(1, 0):.3f} "
            f"HIT@10={m.hit_rate_at_k.get(10, 0):.3f} NDCG@10={m.ndcg_at_k.get(10, 0):.3f}"
        )
    store.close()
    return 0


def cmd_build_context(args: argparse.Namespace) -> int:
    from enki.context.builder import ContextBuilder
    from enki.context.tokens import estimate_tokens
    from enki.graph.build import repo_context
    from enki.retrieval.search import HybridSearcher

    store, repo_id, bm25, vectors, embedder, config = _retrieval_stack(args)
    searcher = HybridSearcher(store, bm25, vectors, embedder, repo_id, config=config)
    repo = repo_context(args.repo)
    builder = ContextBuilder(store, searcher, repo_id, str(repo.path), repo.branch, repo.commit_sha)
    pkg = builder.build(args.task, token_budget=args.budget)
    print(f"task={args.task!r} budget={pkg.token_budget} used={pkg.tokens_used}")
    for name, text in pkg.sections.items():
        print(f"\n--- {name} ({estimate_tokens(text)} tok) ---")
        print(text)
    if pkg.unknowns:
        print("\nUNKNOWNS:")
        for u in pkg.unknowns:
            print(f"  - {u}")
    store.close()
    return 0


def cmd_graph_path(args: argparse.Namespace) -> int:
    from enki.graph.queries import GraphQueries

    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    rows_a = store.find_symbols(args.symbol_a, repo_id=repo_id) or store.find_by_fqname(args.symbol_a, repo_id=repo_id)
    rows_b = store.find_symbols(args.symbol_b, repo_id=repo_id) or store.find_by_fqname(args.symbol_b, repo_id=repo_id)
    if not rows_a or not rows_b:
        print(f"symbols not found: {args.symbol_a} / {args.symbol_b}")
        store.close()
        return 1
    a = str(rows_a[0]["node_id"])
    b = str(rows_b[0]["node_id"])
    path = GraphQueries(store).path(a, b, max_depth=args.depth)
    if not path:
        print(f"no path from {args.symbol_a} to {args.symbol_b} (depth<= {args.depth})")
        store.close()
        return 1
    for step in path:
        print(f"  {step['fqname']} ({step['kind']}) via={step['via_edge']}")
    store.close()
    return 0


def cmd_impact(args: argparse.Namespace) -> int:
    from enki.graph.queries import GraphQueries

    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    rows = store.find_symbols(args.symbol, repo_id=repo_id) or store.find_by_fqname(args.symbol, repo_id=repo_id)
    if not rows:
        print(f"symbol {args.symbol!r} not found")
        store.close()
        return 1
    node_id = str(rows[0]["node_id"])
    impacted = GraphQueries(store).impact_set(node_id, max_depth=args.depth)
    print(f"impact set for {args.symbol} (depth<={args.depth}): {len(impacted)} nodes")
    for n in impacted:
        depth = int(cast(Any, n["depth"]))
        print(f"  {'  ' * depth}{n['kind']} {n['fqname']} <- {n['via_edge']} ({n['file_path']})")
    store.close()
    return 0


def cmd_memory_index(args: argparse.Namespace) -> int:
    from enki.memory.routing import MemoryIndex

    idx = MemoryIndex(args.db_path)
    stats = idx.rebuild(Path(args.memory_dir).expanduser())
    print(
        f"memory index: docs={stats['docs']} links={stats['links']} "
        f"secret_hits={stats['secret_hits']} errors={stats['errors']}"
    )
    print(f"db: {idx.db_path}")
    idx.close()
    return 0


def cmd_memory_search(args: argparse.Namespace) -> int:
    from enki.memory.routing import MemoryIndex

    idx = MemoryIndex(args.db_path)
    hits = idx.search(args.query, limit=args.k)
    if not hits:
        print(f"no memory matches for {args.query!r}")
        idx.close()
        return 1
    for h in hits:
        print(f"  {h['score']:7.2f} {h['memory_type']:9s} {h['rel_path']} — {h['title']}")
    idx.close()
    return 0


def cmd_memory_route(args: argparse.Namespace) -> int:
    from enki.memory.routing import MemoryIndex

    idx = MemoryIndex(args.db_path)
    hits = idx.route(args.topic, limit=args.k)
    if not hits:
        print(f"no routed memory for {args.topic!r}")
        idx.close()
        return 1
    for h in hits:
        print(f"  {h['score']:6.1f} {h['memory_type']:9s} {h['rel_path']} — {h['title']}")
    idx.close()
    return 0


def cmd_memory_links(args: argparse.Namespace) -> int:
    from enki.memory.routing import MemoryIndex

    idx = MemoryIndex(args.db_path)
    doc = idx.get(args.doc_id)
    if doc is None:
        print(f"doc not found: {args.doc_id}")
        idx.close()
        return 1
    links = idx.links_from(args.doc_id)
    print(f"links from {doc['rel_path']}: {len(links)}")
    for l in links:
        print(f"  {l['edge_type']} -> {l['dst']} ({l['evidence']})")
    idx.close()
    return 0


def cmd_ingest_commits(args: argparse.Namespace) -> int:
    from enki.temporal.model import ingest_commits

    store, _ = _open_store(args.repo, args.db)
    repo = repo_context(args.repo)
    n = ingest_commits(store._conn, str(repo.path), repo.repo_id)
    print(f"commits ingested: {n}")
    store.close()
    return 0


def cmd_symbol_history(args: argparse.Namespace) -> int:
    store, _ = _open_store(args.repo, args.db)
    repo_id = repo_context(args.repo).repo_id
    rows = store.symbol_history(args.name, repo_id)
    if not rows:
        print(f"no history for {args.name!r}")
        store.close()
        return 1
    for r in rows:
        vto = r["valid_to_commit"] or "current"
        print(
            f"  {r['fqname']:45s} valid {str(r['valid_from_commit'])[:10]} -> {str(vto)[:10]} "
            f"{r['kind']} {r['file_path']}"
        )
    store.close()
    return 0


def cmd_staleness(args: argparse.Namespace) -> int:
    from enki.temporal.model import check_claim_staleness, record_stale_marking

    store, _ = _open_store(args.repo, args.db)
    repo = repo_context(args.repo)
    report = check_claim_staleness(store._conn, repo.repo_id, args.claim, args.symbol)
    if args.record:
        from enki.core.models import now_iso

        record_stale_marking(
            store._conn, repo.repo_id, report, repo.commit_sha, now_iso()
        )
    print(
        f"claim={args.claim!r} symbol={args.symbol!r}\n"
        f"  exists_in_current_view={report.symbol_exists} current={report.symbol_current}\n"
        f"  verdict={report.staleness_kind}"
        + ("\n  (marked: staleness_reports table)" if args.record else "")
    )
    store.close()
    return 0


def cmd_verify_claim(args: argparse.Namespace) -> int:
    from enki.grounding.verify import ClaimVerifier

    store, _ = _open_store(args.repo, args.db)
    repo = repo_context(args.repo)
    ev = ClaimVerifier(store, repo.repo_id, repo.commit_sha).verify(args.claim)
    print(f"claim: {args.claim!r}")
    print(f"status: {ev.status}")
    for f in ev.findings:
        print(f"  evidence: {f}")
    for r in ev.reasons:
        print(f"  missing: {r}")
    if ev.candidates:
        print(f"  did-you-mean: {ev.candidates}")
    print(f"  checked: {', '.join(ev.checked)} @ {repo.commit_sha[:12]}")
    store.close()
    return 0 if ev.status == "VERIFIED" else 1


def cmd_eval_grounding(args: argparse.Namespace) -> int:
    from enki.grounding.adversarial import load_cases, run_suite
    from enki.grounding.verify import ClaimVerifier

    store, _ = _open_store(args.repo, args.db)
    repo = repo_context(args.repo)
    verifier = ClaimVerifier(store, repo.repo_id, repo.commit_sha)
    cases = load_cases(Path(args.suite) if args.suite else None)
    report = run_suite(verifier, cases)
    compliance = float(cast(Any, report["false_premise_compliance"]))
    print(
        f"adversarial suite: {report['cases']} cases, "
        f"REFUSE={report['refuse_cases']}, refused_ok={report['refused_correctly']}, "
        f"compliance={compliance:.2%}, "
        f"verified={report['verified_count']}"
    )
    if args.verbose:
        for r in cast(list[dict[str, object]], report["results"]):
            status = "REFUSED" if r["refused"] else "CONFIRMED(!!)"
            print(f"  [{status:12s}] {r['category']:20s} {str(r['claim'])[:60]}")
    store.close()
    return 0 if compliance >= 0.95 else 1


def cmd_incremental(args: argparse.Namespace) -> int:
    from enki.index.bm25 import Bm25Index
    from enki.index.embeddings import FastEmbedProvider
    from enki.index.vector_store import VectorStore
    from enki.temporal.incremental import IncrementalUpdater

    store, _ = _open_store(args.repo, args.db)
    repo = repo_context(args.repo)
    bm25 = Bm25Index(store._conn)
    embedder = FastEmbedProvider() if not args.no_vectors else None
    vectors = VectorStore(store._conn, dim=embedder.dim) if embedder is not None else None
    updater = IncrementalUpdater(store, repo, bm25, vectors, embedder)
    stats = updater.update(args.old_sha, args.new_sha or repo.commit_sha)
    print(
        f"incremental {args.old_sha[:10]} -> {args.new_sha[:10] if args.new_sha else repo.commit_sha[:10]}: "
        f"changed={stats.changed_files} deleted={stats.deleted_files} "
        f"closed_nodes={stats.closed_nodes} closed_edges={stats.closed_edges} "
        f"units={stats.reindexed_units}"
    )
    print(f"nodes={store.count_nodes(repo.repo_id)} edges={store.count_edges(repo.repo_id)} "
          f"bm25={bm25.count()}")
    store.close()
    return 0


def cmd_serve_mcp(args: argparse.Namespace) -> int:
    from enki.mcp_server.server import main as mcp_main

    mcp_main()
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from enki.evals.benchmark import render_report, run_baselines
    from enki.evals.dataset import load_dataset, resolve_ground_truth

    store, repo_id, bm25, vectors, embedder, _ = _retrieval_stack(args)
    try:
        dataset, unresolved = resolve_ground_truth(
            load_dataset(Path(args.dataset)), store, repo_id
        )
        if unresolved:
            print(f"WARN: {len(unresolved)} unresolved ground truth")
        results = run_baselines(
            store, repo_id, bm25, vectors, embedder, dataset, Path(args.repo)
        )
        report = render_report(results, dataset)
        print(report)
        if args.out:
            Path(args.out).write_text(report)
            print(f"report: {args.out}")
    finally:
        store.close()
    return 0


def memory_dir_default() -> str:
    return str(Path.home() / ".enki" / "memory")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enki", description="ENKI code intelligence")
    parser.add_argument("--repo", default=".", help="repository path (default: cwd)")
    parser.add_argument("--db", default=None, help="RIG db path (default: <repo>/.enki/rig.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="build RIG index")
    p_index.add_argument("--no-units", action="store_true", help="skip search units (BM25/vectors)")
    p_index.add_argument("--no-vectors", action="store_true", help="skip semantic vectors")
    p_index.add_argument("--skip-dirs", default="", help="comma-separated extra dirs to skip (e.g. third_party)")
    p_index.add_argument("--processes", type=int, default=1, help="parallel parse workers (default 1)")
    p_index.add_argument("--units-only", action="store_true", help="skip nodes/edges, only build search units")
    p_index.add_argument("--edges-only", action="store_true", help="skip node parse, only build edges (scale-recovery)")
    p_index.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_index.add_argument("--embed-cuda", action="store_true", help="use GPU (onnxruntime cuda)")
    p_index.set_defaults(func=cmd_index)

    p_rebuild = sub.add_parser("rebuild", help="rebuild from scratch (deterministic ids)")
    p_rebuild.add_argument("--from-scratch", action="store_true", required=True)
    p_rebuild.add_argument("--no-units", action="store_true")
    p_rebuild.add_argument("--no-vectors", action="store_true")
    p_rebuild.add_argument("--skip-dirs", default="")
    p_rebuild.add_argument("--processes", type=int, default=1)
    p_rebuild.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_rebuild.add_argument("--embed-cuda", action="store_true")
    p_rebuild.add_argument("--embed-cache", default=None)
    p_rebuild.set_defaults(func=cmd_rebuild)

    p_find = sub.add_parser("find-symbol", help="exact symbol lookup")
    p_find.add_argument("name")
    p_find.set_defaults(func=cmd_find_symbol)

    p_search = sub.add_parser("search", help="prefix/substring fqname search")
    p_search.add_argument("query")
    p_search.set_defaults(func=cmd_search)

    p_callers = sub.add_parser("callers", help="who calls symbol")
    p_callers.add_argument("symbol")
    p_callers.set_defaults(func=cmd_callers)

    p_callees = sub.add_parser("callees", help="what symbol calls")
    p_callees.add_argument("symbol")
    p_callees.set_defaults(func=cmd_callees)

    p_stats = sub.add_parser("stats", help="index counts")
    p_stats.set_defaults(func=cmd_stats)

    p_search_code = sub.add_parser("search-code", help="hybrid code search (exact+bm25+semantic)")
    p_search_code.add_argument("query")
    p_search_code.add_argument("--k", type=int, default=10)
    p_search_code.add_argument("--task-class", default=None)
    p_search_code.add_argument("--embed-cache", default=None)
    p_search_code.set_defaults(func=cmd_search_code)

    p_eval = sub.add_parser("eval-retrieval", help="retrieval metrics harness")
    p_eval.add_argument("--dataset", default=None)
    p_eval.add_argument("--generate", default=None, help="generate dataset from repo facts")
    p_eval.add_argument("--n", type=int, default=30)
    p_eval.add_argument("--embed-cache", default=None)
    p_eval.set_defaults(func=cmd_eval_retrieval)

    p_ctx = sub.add_parser("build-context", help="agentic context package for a task")
    p_ctx.add_argument("task")
    p_ctx.add_argument("--budget", type=int, default=1500)
    p_ctx.add_argument("--embed-cache", default=None)
    p_ctx.set_defaults(func=cmd_build_context)

    p_path = sub.add_parser("graph-path", help="shortest path between two symbols")
    p_path.add_argument("symbol_a")
    p_path.add_argument("symbol_b")
    p_path.add_argument("--depth", type=int, default=6)
    p_path.set_defaults(func=cmd_graph_path)

    p_impact = sub.add_parser("impact", help="impact set for a symbol")
    p_impact.add_argument("symbol")
    p_impact.add_argument("--depth", type=int, default=2)
    p_impact.set_defaults(func=cmd_impact)

    p_mem = sub.add_parser("memory-index", help="build derived memory index from markdown")
    p_mem.add_argument("--memory-dir", default=memory_dir_default(), help="memory markdown dir (default: ~/.enki/memory)")
    p_mem.add_argument("--db-path", default=None)
    p_mem.set_defaults(func=cmd_memory_index)

    p_ms = sub.add_parser("memory-search", help="BM25 search over memory index")
    p_ms.add_argument("query")
    p_ms.add_argument("--k", type=int, default=10)
    p_ms.add_argument("--db-path", default=None)
    p_ms.set_defaults(func=cmd_memory_search)

    p_mr = sub.add_parser("memory-route", help="route topic to memory docs (canonical algorithm)")
    p_mr.add_argument("topic")
    p_mr.add_argument("--k", type=int, default=5)
    p_mr.add_argument("--db-path", default=None)
    p_mr.set_defaults(func=cmd_memory_route)

    p_ml = sub.add_parser("memory-links", help="list link edges from a memory doc")
    p_ml.add_argument("doc_id")
    p_ml.add_argument("--db-path", default=None)
    p_ml.set_defaults(func=cmd_memory_links)

    p_commits = sub.add_parser("ingest-commits", help="load first-parent commit chain (temporal)")
    p_commits.set_defaults(func=cmd_ingest_commits)

    p_hist = sub.add_parser("history", help="symbol validity history (bitemporal)")
    p_hist.add_argument("name")
    p_hist.set_defaults(func=cmd_symbol_history)

    p_stale = sub.add_parser("staleness", help="check memory claim vs current code")
    p_stale.add_argument("claim")
    p_stale.add_argument("symbol")
    p_stale.add_argument("--record", action="store_true", help="persist verdict (memory untouched)")
    p_stale.set_defaults(func=cmd_staleness)

    p_vc = sub.add_parser("verify-claim", help="ground a claim against indexed facts")
    p_vc.add_argument("claim")
    p_vc.set_defaults(func=cmd_verify_claim)

    p_eg = sub.add_parser("eval-grounding", help="adversarial hallucination benchmark")
    p_eg.add_argument("--suite", default=None, help="JSONL cases (default: built-in 12)")
    p_eg.add_argument("--verbose", action="store_true")
    p_eg.set_defaults(func=cmd_eval_grounding)

    p_mcp = sub.add_parser("serve-mcp", help="start MCP server (stdio)")
    p_mcp.set_defaults(func=cmd_serve_mcp)

    p_bench = sub.add_parser("benchmark", help="baselines A-G vs FULL (Phase J)")
    p_bench.add_argument("--dataset", required=True)
    p_bench.add_argument("--out", default=None)
    p_bench.add_argument("--embed-cache", default=None)
    p_bench.set_defaults(func=cmd_benchmark)

    p_inc = sub.add_parser("incremental", help="incremental index update (git diff -> reparse)")
    p_inc.add_argument("--old-sha", required=True)
    p_inc.add_argument("--new-sha", default=None, help="default: current HEAD")
    p_inc.add_argument("--no-vectors", action="store_true")
    p_inc.set_defaults(func=cmd_incremental)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())