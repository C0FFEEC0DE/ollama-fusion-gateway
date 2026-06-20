"""FastAPI application exposing OpenAI-compatible endpoints."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import Response, StreamingResponse
from pydantic import ValidationError

from .config import (
    DEFAULT_CONFIG_PATH,
    FusionPreset,
    GatewayConfig,
    build_settings,
    load_config,
)
from .fusion.orchestrator import FusionOrchestrator
from .fusion.presets import PresetManager
from .logging_config import configure_logging
from .middleware import MetricsCollector, add_production_middleware
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    FusionExtension,
    Message,
    ModelInfo,
    ModelsResponse,
)
from .ollama_client import OllamaClient
from .search import create_search_provider
from .search.base import SearchProvider
from .streaming import stream_fusion_response

logger = logging.getLogger(__name__)


class BodySizeMiddleware:
    """ASGI middleware rejecting requests whose body exceeds the size limit."""

    def __init__(self, app: Any, max_body_size: int = 20 * 1024 * 1024) -> None:
        self.app = app
        self.max_body_size = max_body_size

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                length = int(content_length.decode())
            except (ValueError, AttributeError):
                length = 0
            if length > self.max_body_size:
                logger.warning(
                    "request body too large",
                    extra={
                        "path": scope.get("path", ""),
                        "content_length": length,
                        "max_body_size": self.max_body_size,
                    },
                )
                await self._send_413(send)
                return

        # Guard chunked or missing Content-Length bodies by wrapping receive.
        total = 0

        async def capped_receive() -> dict[str, Any]:
            nonlocal total
            message = cast(dict[str, Any], await receive())
            if message.get("type") == "http.request":
                body = message.get("body") or b""
                total += len(cast(bytes, body))
                if total > self.max_body_size:
                    logger.warning(
                        "request body too large",
                        extra={
                            "path": scope.get("path", ""),
                            "content_length": "chunked",
                            "max_body_size": self.max_body_size,
                        },
                    )
                    raise RuntimeError("Request body too large")
            return message

        await self.app(scope, capped_receive, send)

    @staticmethod
    async def _send_413(send: Any) -> None:
        await send({"type": "http.response.start", "status": 413, "headers": []})
        await send({"type": "http.response.body", "body": b"Request body too large"})


@dataclass
class AppState:
    """Typed container for application state attached to FastAPI app.state."""

    client: OllamaClient
    gateway: GatewayConfig
    search: SearchProvider | None
    fusion: Any
    presets: PresetManager
    orchestrator: FusionOrchestrator


def _load_app_config() -> dict[str, Any]:
    path: Path | str = DEFAULT_CONFIG_PATH
    if isinstance(path, Path) and not path.exists():
        # Look for config.yaml next to cwd or use env-only defaults.
        import os

        cwd_config = os.path.join(os.getcwd(), "config.yaml")
        if os.path.exists(cwd_config):
            path = cwd_config
    return load_config(path)


def _setup_state(config: dict[str, Any]) -> AppState:
    ollama_cfg, gateway_cfg, search_cfg, fusion_cfg = build_settings(config)
    client = OllamaClient(ollama_cfg)
    search_provider: SearchProvider | None = None
    if search_cfg.api_key or search_cfg.provider == "searxng":
        search_provider = create_search_provider(
            search_cfg.provider,
            search_cfg.api_key,
            search_cfg.max_results,
            search_cfg.base_url,
        )
    preset_manager = PresetManager(fusion_cfg)
    orchestrator = FusionOrchestrator(client, fusion_cfg, search_provider)
    return AppState(
        client=client,
        gateway=gateway_cfg,
        search=search_provider,
        fusion=fusion_cfg,
        presets=preset_manager,
        orchestrator=orchestrator,
    )


def _state(request: Request) -> AppState:
    """Return typed application state from the current request."""
    return cast(AppState, request.app.state.state)


def _auth(authorization: str | None, gateway: GatewayConfig) -> None:
    if not gateway.auth_token:
        return
    expected = f"Bearer {gateway.auth_token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing Authorization header")


def _resolve_fusion_preset(
    model: str,
    fusion: FusionExtension | dict[str, Any] | None,
    presets: PresetManager,
) -> FusionPreset | None:
    """Return preset if request should use Fusion mode, else None."""
    # Direct fusion body flag.
    enabled = getattr(fusion, "enabled", None)
    if enabled is None and isinstance(fusion, dict):
        enabled = fusion.get("enabled")
    if enabled:
        preset_name = getattr(fusion, "preset", None) or presets.default_preset
        if isinstance(fusion, dict):
            preset_name = fusion.get("preset") or preset_name
        return presets.get(preset_name)

    # Model alias.
    if model == "ollama-fusion":
        return presets.get(presets.default_preset)

    # Preset prefix.
    if model.startswith("ollama-fusion/"):
        preset_name = model[len("ollama-fusion/") :]
        return presets.get(preset_name)

    return None


def create_app(
    config: dict[str, Any] | None = None,
    *,
    max_body_size: int = 20 * 1024 * 1024,
) -> FastAPI:
    """Create and configure a new FastAPI application instance."""
    configure_logging()

    if config is None:
        config = _load_app_config()

    state = _setup_state(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await state.client.close()
        if state.search is not None:
            await state.search.close()

    app = FastAPI(
        title="Ollama Fusion Gateway",
        description="OpenAI-compatible gateway with multi-model Fusion orchestration on Ollama Cloud",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.state = state

    add_production_middleware(app, max_body_size=max_body_size)
    app.add_middleware(BodySizeMiddleware, max_body_size=max_body_size)

    @app.get("/health")
    async def health(
        request: Request,
        check_ollama: bool = Query(default=False),
    ) -> dict[str, Any]:
        """Health endpoint. Set ?check_ollama=true to also verify upstream reachability."""
        client = _state(request).client
        if not check_ollama:
            return {"status": "ok", "ollama_checked": False}

        try:
            await client.list_models()
            return {"status": "ok", "ollama_checked": True, "ollama_status": "reachable"}
        except Exception as exc:
            logger.warning("health check: ollama unreachable", exc_info=True)
            return {
                "status": "degraded",
                "ollama_checked": True,
                "ollama_status": "unreachable",
                "detail": str(exc),
            }

    @app.get("/v1/models")
    async def list_models(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> ModelsResponse:
        state = _state(request)
        _auth(authorization, state.gateway)
        client = state.client
        presets = state.presets

        try:
            remote_models = await client.list_models()
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Failed to list Ollama models: {exc}"
            ) from exc

        models: list[ModelInfo] = []
        seen: set[str] = set()
        for item in remote_models:
            model_id = item.get("id") or item.get("name")
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            models.append(
                ModelInfo(
                    id=model_id,
                    object="model",
                    created=item.get("created"),
                    owned_by=item.get("owned_by", "ollama-cloud"),
                )
            )

        # Add virtual Fusion models.
        for name, _info in presets.list().items():
            model_id = f"ollama-fusion/{name}"
            if model_id not in seen:
                models.append(
                    ModelInfo(
                        id=model_id,
                        object="model",
                        created=int(time.time()),
                        owned_by="ollama-fusion-gateway",
                    )
                )
        if "ollama-fusion" not in seen:
            models.append(
                ModelInfo(
                    id="ollama-fusion",
                    object="model",
                    created=int(time.time()),
                    owned_by="ollama-fusion-gateway",
                )
            )

        return ModelsResponse(data=models)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Response | StreamingResponse | ChatCompletionResponse:
        state = _state(request)
        _auth(authorization, state.gateway)

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        try:
            req = ChatCompletionRequest(**body)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=exc.errors(include_url=False),
            ) from exc
        fusion_body = req.fusion or body.get("fusion")
        try:
            preset = _resolve_fusion_preset(req.model, fusion_body, state.presets)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if preset is None:
            # Proxy to Ollama Cloud as-is.
            logger.info(
                "proxying chat completion to Ollama",
                extra={"model": req.model, "stream": req.stream},
            )
            return await state.client.proxy_request(request, "/chat/completions")

        # Fusion mode.
        logger.info(
            "running fusion pipeline",
            extra={
                "preset": preset.description or "unknown",
                "panel": preset.panel,
                "judge": preset.judge,
                "final": preset.final,
                "stream": req.stream,
            },
        )
        messages = [msg.model_dump(exclude_none=True) for msg in req.messages]

        effective_max_tokens = (
            req.max_tokens if req.max_tokens is not None else req.max_completion_tokens
        )
        result = await state.orchestrator.run(
            preset=preset,
            messages=messages,
            temperature=req.temperature,
            max_tokens=effective_max_tokens,
        )
        logger.info(
            "fusion pipeline completed",
            extra={
                "preset": preset.description or "unknown",
                "usage": result.usage,
                "finish_reason": result.finish_reason,
            },
        )

        if req.stream:
            return StreamingResponse(
                stream_fusion_response(
                    content=result.content,
                    model=result.model,
                    usage=result.usage,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        response = result.to_openai_response()
        return ChatCompletionResponse(
            id=response["id"],
            created=response["created"],
            model=response["model"],
            choices=[
                Choice(
                    index=0,
                    message=Message(role="assistant", content=result.content),
                    finish_reason=result.finish_reason,
                )
            ],
            usage=result.usage,
        )

    @app.post("/v1/completions", response_model=None)
    async def completions(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Response:
        state = _state(request)
        _auth(authorization, state.gateway)
        return await state.client.proxy_request(request, "/completions")

    @app.post("/v1/embeddings", response_model=None)
    async def embeddings(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Response:
        state = _state(request)
        _auth(authorization, state.gateway)
        return await state.client.proxy_request(request, "/embeddings")

    @app.get("/v1/fusion/presets")
    async def fusion_presets(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        state = _state(request)
        _auth(authorization, state.gateway)
        return {"object": "list", "data": state.presets.list()}

    @app.get("/metrics")
    async def metrics(request: Request) -> dict[str, Any]:
        """Expose in-memory request metrics. Protect this endpoint in production."""
        metrics_collector = cast(MetricsCollector, request.app.state.metrics)
        return metrics_collector.as_dict()

    return app


# Backwards-compatible module-level app used by run.sh and simple imports.
app = create_app()


if __name__ == "__main__":
    import uvicorn

    state = cast(AppState, app.state.state)
    uvicorn.run(app, host=state.gateway.host, port=state.gateway.port)
