# Changelog

## v0.1.0

### Features
- index a directory of source files into a local SQLite vector store
- semantic search over the index from the CLI
- run as an MCP server (stdio) exposing a `search_code` tool to any MCP client
- provider-agnostic embeddings: OpenAI, or a local server via `--base-url`
- pluggable document sources, so the same engine can index more than code
- zero runtime dependencies (standard library only)

Initial release.
