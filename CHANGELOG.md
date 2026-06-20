# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-06-20

### Added

- Initial production-ready release of Ollama Fusion Gateway.
- OpenAI-compatible endpoints: `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`.
- Fusion pipeline: parallel panel models, judge analysis, final synthesis.
- Preset manager with `general-high`, `general-budget`, and `coding` presets, plus custom preset support.
- `web_search` tool integration for panel models with Brave, Serper, and SearXNG providers.
- SSE streaming for both proxy and Fusion responses.
- Production middleware: CORS, structured JSON request logging, token-bucket rate limiting, body-size guard.
- Pydantic configuration loading from `config.yaml`, `.env`, and environment variables.
- Dockerfile with non-root user and built-in healthcheck.
- Docker Compose example.
- GitHub Actions CI with lint, type check, 100% coverage gate, and Docker build verification.
- Pre-commit configuration with ruff, mypy, and pytest hooks.
- 100% test coverage across all modules.
