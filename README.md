# Enki — Persistent Code Intelligence & Agent Harness (Code-RAG)

**Enki** is a persistent code-intelligence and retrieval layer built to let autonomous coding agents navigate multi-million-line repositories accurately without hallucinating files, symbols, or APIs.

Instead of feeding raw repo dumps or relying purely on naive vector search, Enki indexes a repository once into a **Repository Intelligence Graph (RIG)** + hybrid search index and serves minimal, provenance-backed context packets to coding agents over **MCP** or CLI.

## Architecture

- **AST & Normalized IR (`tree-sitter`):** Extracts files, classes, functions, call/import edges, and symbol signatures for Python and C/C++ repositories.
- **Repository Intelligence Graph (RIG):** Bitemporal graph (`valid_from` / `valid_to` commit + observation timestamp) with incremental updates and exact provenance on every fact.
- **Hybrid Code Retrieval (RRF):** Combines exact symbol lookup, SQLite FTS5/BM25 lexical search, and dense embeddings (`fastembed` + `sqlite-vec`) fused via Reciprocal Rank Fusion.
- **Hallucination Firewall:** Enforces *no evidence → no fact* — every returned symbol, file path, and call relation is verified against the indexed commit graph.
- **Shared Agent Memory with Secret Redaction:** Indexes project memory/notes alongside code with built-in automatic secret redaction before retrieval.
- **MCP Server Surface:** Exposes bounded, token-budgeted context builders (`understand_task`, symbol/call-graph queries, impact analysis) directly to coding agents.

## Stress-Test Benchmark (Chromium Scale)

Validated on a live **Chromium-scale C++/Python index**:
- **880K+ AST/IR nodes**
- **2.2M+ dependency & call edges**
- **820K+ semantic vectors (768d)**

## Quick Start

Requires **Python 3.10+**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run the full test suite (101 unit & integration tests)
pytest -q

# Index a repository and query via CLI
enki --help
```

## Repository Structure

```text
enki/          # Core indexer, AST/IR extractors, RIG SQLite store, hybrid RRF, MCP server, secret redactor
configs/       # Retrieval and fusion configuration presets
tests/         # 101 pytest unit & integration tests
pyproject.toml # Package metadata, strict mypy & ruff configuration
```

## License

MIT — see [LICENSE](LICENSE).
