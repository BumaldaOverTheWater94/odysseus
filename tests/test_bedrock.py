"""Exercise the same pinned transports used by model setup, chat and tools."""

import json

import httpx
import pytest

from routes import model_routes
from src import llm_core
from src import model_capabilities as mc
from src import model_capability_readers as readers
from src.bedrock_transport import ModelTransport
from src.endpoint_resolver import build_chat_url, build_headers
from src.url_safety import SafeSyncTransport

RUNTIME = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
MANTLE = "https://bedrock-mantle.us-east-1.api.aws/v1"


@pytest.mark.parametrize("base", [RUNTIME, MANTLE, MANTLE.replace("/v1", "/openai/v1")])
def test_exact_bedrock_origin_and_path(base):
    for url in (base, base + "/", build_chat_url(base), base + "/models"):
        assert readers.detect_vendor(url) == "bedrock"
        assert llm_core._detect_provider(url) == "bedrock"
    for url in (
        "http:" + base[6:],
        "https://example.org/" + base,
        base.replace(".us-east-1", ".invalid.us-east-1"),
        base.replace("https://", "https://u@"),
        base + "?redirect=1",
        base + "/other",
        "https://s3.us-east-1.amazonaws.com/openai/v1",
    ):
        assert readers.detect_vendor(url) != "bedrock"
        assert llm_core._detect_provider(url) != "bedrock"


def test_picker_distinguishes_routes_for_one_model():
    assert model_routes._model_display_name("chat/model", "bedrock") == "Chat · model"
    assert (
        model_routes._model_display_name("responses/model", "bedrock")
        == "Responses · model"
    )
    assert model_routes._model_display_name("chat/model", "openai") == "model"


async def test_regular_tool_smoke_sends_tools_and_inspects_arguments(monkeypatch):
    from scripts import bedrock_smoke

    monkeypatch.setenv("BEDROCK_TEST_SURFACE", "mantle-responses")
    monkeypatch.setenv("BEDROCK_TEST_MODE", "tool")
    monkeypatch.setenv("BEDROCK_TEST_STREAM", "0")
    monkeypatch.setenv("BEDROCK_TEST_MODEL", "openai.gpt-5.4")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "fixture")
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        assert request.url.path == "/openai/v1/responses"
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "example",
                        "name": "locate",
                        "arguments": '{"city":"Paris"}',
                    }
                ],
            },
        )

    async with httpx.AsyncClient(
        transport=ModelTransport(httpx.MockTransport(handle))
    ) as client:
        monkeypatch.setattr(llm_core, "_http_client", client)
        await bedrock_smoke.main()
    assert len(seen) == 1
    assert seen[0]["stream"] is False
    assert seen[0]["tools"][0]["name"] == "locate"


async def test_incomplete_responses_arguments_never_dispatch(monkeypatch):
    def handle(request):
        frames = [
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "function_call", "call_id": "x", "name": "locate"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "delta": '{"ci',
            },
            {"type": "response.incomplete", "response": {"status": "incomplete"}},
        ]
        return httpx.Response(
            200, content="".join(f"data: {json.dumps(x)}\n\n" for x in frames)
        )

    async with httpx.AsyncClient(
        transport=ModelTransport(httpx.MockTransport(handle))
    ) as client:
        monkeypatch.setattr(llm_core, "_http_client", client)
        events = [
            event
            async for event in llm_core.stream_llm(
                MANTLE,
                "responses/example",
                [{"role": "user", "content": "test"}],
                headers=build_headers("fixture", MANTLE),
            )
        ]
        assert any("event: error" in event for event in events)
        assert not any("tool_calls" in event for event in events)


def test_exact_capability_join_and_endpoint_scope():
    model = {
        "modelId": "fixture:0",
        "inputModalities": ["TEXT", "IMAGE"],
        "outputModalities": ["TEXT"],
        "responseStreamingSupported": True,
    }
    arn = "arn:aws:bedrock:us-east-2::foundation-model/"
    payload = {
        "modelSummaries": [model],
        "inferenceProfileSummaries": [
            {
                "inferenceProfileId": "profile-1",
                "models": [{"modelArn": arn + "fixture:0"}],
            },
            {
                "inferenceProfileId": "profile-2",
                "models": [{"modelArn": arn + "fixture"}],
            },
            {
                "inferenceProfileId": "profile-3",
                "models": [
                    {"modelArn": arn + "fixture:0"},
                    {"modelArn": arn + "other:0"},
                ],
            },
        ],
    }
    records = readers.records_from_payload(payload, base_url=RUNTIME, endpoint_id="one")
    foundation, profile, near, mixed = records
    assert foundation.capability == profile.capability
    assert foundation.stable_model_id != profile.stable_model_id
    assert mc.CAP_VISION in profile.capability.capabilities
    assert mc.CAP_STREAMING in profile.capability.capabilities
    assert mc.CAP_TOOL_CALL not in profile.capability.capabilities
    assert near.capability.family == mixed.capability.family == mc.FAMILY_UNKNOWN
    assert (
        readers.records_from_payload(
            {**payload, "catalogVersion": "future"}, vendor="bedrock"
        )
        == ()
    )
    [entry] = readers.records_from_payload(
        {"data": [{"id": "vision-tool-model"}]}, base_url=MANTLE
    )
    assert entry.capability.family == mc.FAMILY_UNKNOWN


def test_profile_and_foundation_with_same_final_segment_stay_distinct(monkeypatch):
    monkeypatch.setattr(llm_core, "list_model_ids", lambda *a, **kw: ["abc"])
    assert (
        llm_core.normalize_model_id(
            RUNTIME, "arn:aws:bedrock:region:account:inference-profile/abc"
        )
        is None
    )


def test_model_setup_uses_catalog_and_native_requests(monkeypatch):
    calls = []

    def handle(self, request):
        calls.append(request)
        assert request.headers["authorization"] == "Bearer fixture"
        if request.url.path == "/foundation-models":
            return httpx.Response(
                200, json={"modelSummaries": [{"modelId": "fixture:0"}]}
            )
        if request.url.path == "/inference-profiles":
            assert request.url.params["type"] == "SYSTEM_DEFINED"
            return httpx.Response(
                200,
                json={
                    "inferenceProfileSummaries": [
                        {"inferenceProfileId": "system.fixture:0"}
                    ]
                },
            )
        assert request.url.host == "bedrock-runtime.us-east-1.amazonaws.com"
        assert request.url.path == "/model/system.fixture:0/converse"
        return httpx.Response(
            200,
            json={
                "output": {"message": {"content": [{"text": "OK"}]}},
                "stopReason": "end_turn",
            },
        )

    monkeypatch.setattr(SafeSyncTransport, "handle_request", handle)
    assert model_routes._probe_endpoint(RUNTIME, "fixture") == [
        "fixture:0",
        "system.fixture:0",
    ]
    assert model_routes._ping_endpoint(RUNTIME, "fixture")["reachable"]
    assert (
        model_routes._probe_single_model(
            RUNTIME, "fixture", "converse/system.fixture:0"
        )["status"]
        == "ok"
    )
    assert (
        llm_core.llm_call(
            RUNTIME,
            "converse/system.fixture:0",
            [{"role": "user", "content": "Test"}],
            headers=build_headers("fixture", RUNTIME),
        )
        == "OK"
    )
    assert len(calls) == 6


@pytest.mark.parametrize(
    "base,service", [(RUNTIME, "bedrock"), (MANTLE, "bedrock-mantle")]
)
async def test_temporary_session_and_key_isolation(monkeypatch, base, service):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "example")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fixture")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "temporary")
    monkeypatch.setenv("ODYSSEUS_BEDROCK_IAM_REGIONS", "us-west-2")
    calls = []

    def handle(request):
        calls.append(request)
        assert request.url.path == "/anthropic/v1/messages"
        assert json.loads(request.content)["model"] == "anthropic.fixture"
        return httpx.Response(
            200,
            json={
                "content": [{"text": "OK", "type": "text"}],
                "stop_reason": "end_turn",
            },
        )

    async with httpx.AsyncClient(
        transport=ModelTransport(httpx.MockTransport(handle))
    ) as client:
        url = build_chat_url(base)
        body = {
            "model": "messages/anthropic.fixture",
            "messages": [{"role": "user", "content": "Test"}],
        }
        with pytest.raises(ValueError, match="enable the Region"):
            await client.post(url, json=body)
        assert calls == []
        monkeypatch.setenv("ODYSSEUS_BEDROCK_IAM_REGIONS", "us-west-2, us-east-1")
        signed = await client.post(url, json=body)
        assert signed.json()["choices"][0]["message"]["content"] == "OK"
        await client.post(url, json=body, headers=build_headers("personal", base))
    assert f"/us-east-1/{service}/aws4_request" in calls[0].headers["authorization"]
    assert calls[0].headers["x-amz-security-token"] == "temporary"
    assert "authorization" not in calls[1].headers
    assert calls[1].headers["x-api-key"] == "personal"


async def test_streamed_response_reaches_chat(monkeypatch):
    def handle(request):
        assert request.url.path == "/v1/responses"
        assert json.loads(request.content)["store"] is False
        return httpx.Response(
            200,
            content=(
                b'data: {"type":"response.output_text.delta","delta":"OK"}\n\n'
                b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'
            ),
        )

    async with httpx.AsyncClient(
        transport=ModelTransport(httpx.MockTransport(handle))
    ) as client:
        monkeypatch.setattr(llm_core, "_http_client", client)
        events = [
            e
            async for e in llm_core.stream_llm(
                MANTLE,
                "responses/example",
                [{"role": "user", "content": "Test"}],
                headers=build_headers("test", MANTLE),
            )
        ]
        assert any('"delta": "OK"' in event for event in events)
        assert events[-1].strip() == "data: [DONE]"
