"""Route only configured regional AWS endpoints through the Bedrock protocols."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator

import httpx

from src.bedrock_wire import Route, Stream, bedrock_base
from src.model_capability_readers import bedrock as catalog


def _prepare(
    request: httpx.Request,
    route: Route,
    key: str | None,
    stream: bool = False,
) -> httpx.Request:
    if request.headers["host"] != request.url.host:
        raise ValueError("Invalid AWS request host")
    headers = route.headers(key, stream)
    if not key:
        # Opt-in on the host, independent of the endpoint owner's configuration.
        regions = os.getenv("ODYSSEUS_BEDROCK_IAM_REGIONS", "").split(",")
        if route.region not in {region.strip() for region in regions}:
            raise ValueError(
                "Configure a Bedrock key or enable the Region for IAM on the server"
            )
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        from botocore.session import get_session

        credentials = get_session().get_credentials()
        if credentials is None:
            raise ValueError("No AWS credentials available for Bedrock")
        aws = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers=headers,
        )
        SigV4Auth(
            credentials.get_frozen_credentials(), route.service, route.region
        ).add_auth(aws)
        headers.update(aws.headers.items())
    request.headers.update(headers)
    request.headers["Accept-Encoding"] = "identity"
    return request


def _token(headers: httpx.Headers) -> str | None:
    value = headers.get("authorization", "")
    if value and (not value.startswith("Bearer ") or not value[7:].strip()):
        raise ValueError("Expected a Bedrock API key")
    return value[7:].strip() or None


def _chat(request: httpx.Request, base: str) -> tuple[httpx.Request, Route, bool]:
    original = json.loads(request.content)
    route = Route(base, original["model"])
    stream = bool(original.get("stream"))
    data = json.dumps(
        route.payload(original), ensure_ascii=False, separators=(",", ":")
    ).encode()
    aws = httpx.Request(
        "POST",
        route.url(stream),
        content=data,
        extensions=request.extensions,
    )
    return _prepare(aws, route, _token(request.headers), stream), route, stream


def _complete(response: httpx.Response, route: Route) -> httpx.Response:
    body = response.json()
    if body.get("error"):
        return response
    return httpx.Response(response.status_code, json=route.completion(body))


def _models(client: httpx.Client, route: Route, key: str | None) -> httpx.Response:
    def get(url: str) -> httpx.Response:
        return client.send(_prepare(client.build_request("GET", url), route, key))

    if route.service == "bedrock-mantle":
        return get(route.origin + "/v1/models")

    origin = f"https://bedrock.{route.region}.amazonaws.com"
    response = get(origin + "/foundation-models?byOutputModality=TEXT")
    if not response.is_success:
        return response

    payload = response.json()
    payload["catalogVersion"] = catalog.CATALOG_VERSION
    # Listing profiles is independently authorized. A key limited to
    # ListFoundationModels can still use the foundation model picker.
    profiles = get(origin + "/inference-profiles?maxResults=1000&type=SYSTEM_DEFINED")
    if profiles.is_success:
        payload["inferenceProfileSummaries"] = profiles.json().get(
            "inferenceProfileSummaries", []
        )
    records = catalog.records_from_payload(payload, base_url=route.base)
    payload["data"] = [{"id": item.model_id} for item in records]
    return httpx.Response(200, json={"data": payload["data"]}, request=response.request)


def request_sync(
    method: str, url: str, headers: dict, *, verify, timeout, **kwargs
) -> httpx.Response:
    from src.url_safety import SafeSyncTransport

    base = bedrock_base(url)
    if not base:
        raise ValueError("Invalid Bedrock destination")
    with httpx.Client(
        transport=SafeSyncTransport(block_private=True, verify=verify),
        timeout=timeout,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        if method == "GET":
            return _models(
                client, Route(base, "catalog"), _token(httpx.Headers(headers))
            )
        request = client.build_request("POST", url, headers=headers, **kwargs)
        aws, route, _ = _chat(request, base)
        response = client.send(aws)
        if response.is_success:
            response = _complete(response, route)
            response.request = aws
        return response


class _AsyncEvents(httpx.AsyncByteStream):
    def __init__(self, response: httpx.Response, route: Route) -> None:
        self.response = response
        self.decoder = Stream(route)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for data in self.response.aiter_bytes():
            for event in self.decoder.feed(data):
                yield event
        yield self.decoder.end()

    async def aclose(self) -> None:
        await self.response.aclose()


class ModelTransport(httpx.AsyncBaseTransport):
    """Use the existing DNS-pinned pool for all model requests."""

    def __init__(self, inner: httpx.AsyncBaseTransport):
        self.inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        base = bedrock_base(str(request.url))
        if (
            not base
            or request.method != "POST"
            or request.url.path != httpx.URL(base).path + "/chat/completions"
        ):
            return await self.inner.handle_async_request(request)
        await request.aread()
        aws, route, stream = await asyncio.to_thread(_chat, request, base)
        response = await self.inner.handle_async_request(aws)
        if not response.is_success:
            return response
        if stream:
            return httpx.Response(
                response.status_code,
                headers={"Content-Type": "text/event-stream"},
                stream=_AsyncEvents(response, route),
            )
        await response.aread()
        return _complete(response, route)

    async def aclose(self) -> None:
        await self.inner.aclose()
