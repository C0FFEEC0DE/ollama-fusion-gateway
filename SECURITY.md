# Security Policy

## Supported Versions

Only the latest release is supported with security updates.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1.0 | :x:                |

## Reporting a Vulnerability

If you discover a security issue, please open a private vulnerability report or email the maintainer directly. Do **not** open a public issue for security-sensitive bugs.

## Security Considerations

- **Gateway auth token**: Set `GATEWAY_AUTH_TOKEN` to require `Authorization: Bearer <token>` on every request. Leave empty only in trusted networks.
- **Ollama API key**: Keep `OLLAMA_API_KEY` in `.env` or a secret manager; never commit it to version control.
- **Search API keys**: Store search provider keys (`SEARCH_API_KEY`) as secrets.
- **Non-root container**: The official Docker image runs as an unprivileged `appuser`.
- **Body size limit**: Requests larger than 20 MB are rejected by `BodySizeMiddleware`.
- **Rate limiting**: In-memory token-bucket rate limiting is enabled by default (120 RPM per IP). Use a Redis-backed limiter for clustered deployments.
- **Reverse proxy**: Run the gateway behind a reverse proxy (nginx, traefik, Caddy) for TLS termination and additional hardening.
- **Metrics endpoint**: `/metrics` exposes internal request counters. Restrict access to monitoring infrastructure via network policy or reverse-proxy rules; do not expose it to the public internet.
