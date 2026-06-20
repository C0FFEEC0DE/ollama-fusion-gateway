# Ollama Fusion Gateway

OpenAI-совместимый шлюз, который внутри оркеструет панель моделей из **Ollama Cloud**, синтезирует их ответы через модель-судью и возвращает финальный ответ.

Работает как прозрачный прокси для обычных запросов, а для специальных моделей (`ollama-fusion` или `ollama-fusion/<preset>`) запускает полноценный Fusion-pipeline.

## Возможности

- `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` — OpenAI-compatible endpoints.
- Параллельный вызов панели моделей (до 8 моделей).
- Инструмент `web_search` для панели моделей (Brave, Serper, SearXNG).
- Модель-судья с JSON-анализом: `consensus`, `contradictions`, `partial_coverage`, `unique_insights`, `blind_spots`.
- Финальная модель, синтезирующая ответ на основе анализа.
- Streaming-ответы в формате SSE.
- Пресеты: `general-high`, `general-budget`, и возможность добавлять свои.
- `/health` для проверки здоровья и `/metrics` для базовых HTTP-метрик.

## Установка

```bash
cd ollama-fusion-gateway
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Или через `uv`:

```bash
uv sync
```

## Настройка

Скопируй пример конфига:

```bash
cp .env.example .env
cp config.yaml.example config.yaml
```

Отредактируй `.env`:

```env
OLLAMA_BASE_URL=https://your-cluster.ollama.cloud/v1
OLLAMA_API_KEY=your-ollama-cloud-api-key

SEARCH_PROVIDER=brave
SEARCH_API_KEY=your-brave-api-key
```

Отредактируй `config.yaml`, чтобы задать свои панели моделей:

```yaml
fusion:
  default_preset: general-high
  presets:
    general-high:
      panel:
        - qwen3:32b
        - llama3.3:70b
        - gemma3:27b
      judge: qwen3:32b
      final: qwen3:32b
```

## Запуск

По умолчанию `./run.sh` запускает сервер в production-режиме (без `--reload`).

```bash
./run.sh
```

Для локальной разработки с автоперезагрузкой:

```bash
GATEWAY_RELOAD=1 ./run.sh
```

Или явно:

```bash
uvicorn ollama_fusion_gateway.main:app --host 0.0.0.0 --port 8000
```

### Быстрый demo без реального Ollama Cloud

Если хочешь увидеть, как gateway отвечает, не подключаясь к Ollama Cloud:

```bash
# Терминал 1 — mock Ollama
make mock-ollama

# Терминал 2 — подготовить demo-окружение и запустить gateway
make demo
python -m uvicorn ollama_fusion_gateway.main:app --host 0.0.0.0 --port 8000

# Терминал 3 — проверить, что работает
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
curl -s -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3:32b","messages":[{"role":"user","content":"Hi"}]}'
```

После demo восстанови свой `.env`:

```bash
mv .env.user.bak .env
```

## Развёртывание

### Docker

```bash
docker build . -t ollama-fusion-gateway
docker run -d -p 8000:8000 --env-file .env ollama-fusion-gateway
```

### Docker Compose

```bash
cp .env.example .env
cp config.yaml.example config.yaml
# отредактируй .env и config.yaml
docker compose up -d
```

Образ запускается от непривилегированного пользователя и содержит встроенный `HEALTHCHECK` на `/health`.

### Kubernetes

Манифесты находятся в `k8s/` и включают Namespace, Secret, ConfigMap, Deployment, Service и Ingress.

```bash
cd k8s
# Отредактируй secret.yaml и configmap.yaml под свои credentials
kubectl apply -k .
```

Требуется настроенный ingress-контроллер (например, NGINX Ingress) и TLS-сертификат.

## Безопасность

См. [SECURITY.md](SECURITY.md) для рекомендаций по аутентификации, хранению секретов, rate limiting и деплою за reverse proxy с TLS.

## Использование

### Обычный запрос (прокси в Ollama Cloud)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:32b",
    "messages": [{"role": "user", "content": "Привет!"}]
  }'
```

### Fusion Mode

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama-fusion/general-high",
    "messages": [{"role": "user", "content": "Объясни квантовые вычисления простыми словами"}]
  }'
```

### Fusion Mode с поиском

Если включён `web_search`, модели панели сами решают, когда искать в интернете.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama-fusion",
    "messages": [{"role": "user", "content": "Какие новости в AI за последнюю неделю?"}]
  }'
```

### Streaming

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama-fusion/general-high",
    "messages": [{"role": "user", "content": "Расскажи про Rust"}],
    "stream": true
  }'
```

## Пресеты

Получить список пресетов:

```bash
curl http://localhost:8000/v1/fusion/presets
```

### Метрики

```bash
curl http://localhost:8000/metrics
```

Возвращает внутренние счётчики: общее число запросов, распределение по HTTP-статусам и срабатывания rate limit. В production защищай этот endpoint на уровне reverse proxy или сетевой политики.

## Архитектура

```
Клиент
  │
  ▼
FastAPI Gateway (/v1/chat/completions)
  │
  ├─ Обычная модель ──► прокси в Ollama Cloud
  │
  └─ ollama-fusion ──► панель моделей (параллельно)
                           │
                           ▼
                    web_search tool (опционально)
                           │
                           ▼
                    judge model (JSON-анализ)
                           │
                           ▼
                    final model (итоговый ответ)
                           │
                           ▼
                    OpenAI-совместимый ответ
```

## Разработка

Команды удобнее запускать через `Makefile`:

```bash
make check          # lint + format check + types + tests with 100% coverage
make lint           # ruff check
make format         # ruff format
make type           # mypy --strict
make test-cov       # pytest with 100% coverage gate
make mock-ollama    # run local mock Ollama server
make demo           # prepare demo env for local testing
make docker         # build Docker image
```

### Тесты

```bash
pytest
```

С покрытием (цель — 100%):

```bash
pytest --cov=ollama_fusion_gateway --cov-report=term-missing
```

### Линтер и типы

```bash
ruff check ollama_fusion_gateway tests
ruff format --check ollama_fusion_gateway tests
mypy ollama_fusion_gateway tests --strict
```

### Pre-commit

```bash
pre-commit install
pre-commit run --all-files
```

## Ограничения

- Fusion Mode не использует streaming на внутренних вызовах; финальный ответ может отдаваться чанками.
- Web-поиск требует внешнего API (Brave/Serper) или самостоятельного SearXNG.
- Ollama Cloud не имеет встроенного поиска; поиск реализован как вызываемый инструмент модели.

## Лицензия

MIT
