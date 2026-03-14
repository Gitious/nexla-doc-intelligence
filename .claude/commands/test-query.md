Run a test query against the MCP server to verify the RAG pipeline works end-to-end.

1. Start the server if not running: `uv run python -m src.server`
2. Use the MCP `query_documents` tool with the question: "$ARGUMENTS"
3. Verify the response includes:
   - A substantive answer (not empty or error)
   - Source citations in [DocName, p.X] format
   - A `sources` array with document names and page numbers
4. If no question provided, use: "What are the main findings of the research papers?"
5. Report the result: answer quality, citation presence, response time.
