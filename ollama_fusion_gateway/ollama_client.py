"""Async HTTP client for Ollama Cloud (OpenAI-compatible API)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

import httpx
from fastapi import HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import OllamaConfig


class OllamaClient:
    """Thin async client over Ollama Cloud's OpenAI-compatible endpoints."""

    def __init__(self, config: OllamaConfig) -> None:
        self.config = config
        self._semaphore = asyncio.Semaphore(config.max_concurrent_requests)
        timeout = httpx.Timeout(config.timeout, connect=10.0)
        headers: dict[str, str] = {"Accept": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self.client = httpx.AsyncClient(
            base_url=config.base_url,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,
        )

    async def close(self) -> None:
        await self.client.aclose()

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    async def chat_completion(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Non-streaming chat completion."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format

        async with self._semaphore:
            response = await self.client.post("/chat/completions", json=body)
            response.raise_for_status()
            return cast(dict[str, Any], response.json())

    async def proxy_request(
        self,
        request: Request,
        path: str,
    ) -> Response | StreamingResponse:
        """Proxy any request to Ollama Cloud, preserving method/body/streaming.

        Streaming requests are detected from the JSON body and forwarded as a
        single streaming request to avoid double work.
        """
        method = request.method
        body = await request.body()
        headers = dict(request.headers)
        # Drop hop-by-hop and host headers; let httpx manage them. Always drop the
        # incoming Authorization header so the gateway token never leaks upstream.
        for key in list(headers.keys()):
            if key.lower() in {
                "host",
                "connection",
                "transfer-encoding",
                "content-length",
                "accept-encoding",
                "authorization",
            }:
                headers.pop(key, None)

        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        content_type = headers.get("content-type", "")
        json_body: dict[str, Any] | None = None
        if content_type.startswith("application/json") and body:
            with contextlib.suppress(Exception):
                json_body = await request.json()

        is_streaming = bool(json_body and json_body.get("stream"))
        request_kwargs: dict[str, Any] = {
            "method": method,
            "url": path,
            "headers": headers,
            "timeout": self.config.timeout,
        }
        if json_body is not None:
            request_kwargs["json"] = json_body
        else:
            request_kwargs["content"] = body

        async with self._semaphore:
            try:
                if is_streaming:

                    async def streamer() -> AsyncIterator[bytes]:
                        try:
                            async with self.client.stream(**request_kwargs) as streamed:
                                # Check status before streaming so non-2xx responses are
                                # surfaced as SSE error chunks instead of raw bytes.
                                if streamed.status_code >= 400:
                                    detail = (await streamed.aread()).decode(errors="replace")
                                    yield (
                                        b'data: {"error": "Ollama returned '
                                        + str(streamed.status_code).encode()
                                        + b": "
                                        + detail.encode(errors="replace")
                                        + b'"}\n\ndata: [DONE]\n\n'
                                    )
                                    return
                                async for chunk in streamed.aiter_bytes():
                                    yield chunk
                        except httpx.TimeoutException:
                            yield b'data: {"error": "Ollama timeout"}\n\ndata: [DONE]\n\n'
                        except httpx.HTTPStatusError as exc:
                            detail = (await exc.response.aread()).decode(errors="replace")
                            yield (
                                b'data: {"error": "Ollama returned '
                                + str(exc.response.status_code).encode()
                                + b": "
                                + detail.encode(errors="replace")
                                + b'"}\n\ndata: [DONE]\n\n'
                            )
                        except httpx.HTTPError:
                            yield b'data: {"error": "Ollama connection error"}\n\ndata: [DONE]\n\n'

                    return StreamingResponse(
                        streamer(),
                        status_code=200,
                        media_type="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                    )

                proxy_response = await self.client.request(**request_kwargs)
                proxy_response.raise_for_status()
            except httpx.TimeoutException as exc:
                raise HTTPException(status_code=504, detail=f"Ollama timeout: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                raise HTTPException(
                    status_code=exc.response.status_code,
                    detail=await exc.response.aread(),
                ) from exc
            except httpx.HTTPError as exc:
                raise HTTPException(status_code=502, detail=f"Ollama error: {exc}") from exc

        response_headers = dict(proxy_response.headers)
        response_headers.pop("content-encoding", None)
        response_headers.pop("transfer-encoding", None)
        return Response(
            content=await proxy_response.aread(),
            status_code=proxy_response.status_code,
            headers=response_headers,
        )

    async def list_models(self) -> list[dict[str, Any]]:
        """Fetch available models from Ollama Cloud."""
        response = await self.client.get("/models")
        response.raise_for_status()
        data = cast(dict[str, Any], response.json())
        return cast(list[dict[str, Any]], data.get("data", data.get("models", [])))


def extract_message_content(completion: dict[str, Any]) -> str:
    """Extract assistant content from a chat completion response."""
    try:
        return completion["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def extract_tool_calls(completion: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract tool calls from a chat completion response."""
    try:
        return completion["choices"][0]["message"].get("tool_calls", []) or []
    except (KeyError, IndexError, TypeError):
        return []


def build_usage(usages: list[dict[str, int] | None]) -> dict[str, int]:
    """Aggregate token usage across multiple completions."""
    totals: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for usage in usages:
        if not usage:
            continue
        totals["prompt_tokens"] += usage.get("prompt_tokens", 0)
        totals["completion_tokens"] += usage.get("completion_tokens", 0)
        totals["total_tokens"] += usage.get("total_tokens", 0)
    return totals


def make_openai_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"
