Run PDF ingestion and report results.

1. Run ingestion: `uv run python -c "import asyncio; from src.ingestion.pdf_parser import parse_pdf_directory; from src.ingestion.chunker import chunk_documents; from src.retrieval.embeddings import embed_chunks; from src.retrieval.vector_store import store_chunks; asyncio.run(main())"` — or if easier, invoke the `ingest_documents` MCP tool.
2. If $ARGUMENTS is provided, use it as the PDF directory path. Otherwise use the default `docs/pdfs/`.
3. Report:
   - Number of PDFs found and processed
   - Total chunks created
   - Any parsing failures or skipped files
   - ChromaDB collection size after ingestion
4. If ingestion fails, diagnose the error (missing API keys, empty directory, etc.) and suggest fixes.
