"""Opt-in check of one real Odysseus model call. Inference is billable."""

import asyncio
import json
import os

from src import llm_core
from src.endpoint_resolver import build_chat_url, build_headers


async def main() -> None:
    surface = os.environ["BEDROCK_TEST_SURFACE"]
    endpoint, api = surface.split("-", 1)
    mode = os.environ.get("BEDROCK_TEST_MODE", "text")
    stream = os.environ.get("BEDROCK_TEST_STREAM") == "1"
    key = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
    if endpoint not in {"runtime", "mantle"} or api not in {
        "chat",
        "responses",
        "messages",
        "invoke",
        "converse",
    }:
        raise ValueError("Select one Bedrock API")
    tools = []
    content = "Reply only OK."
    if mode == "tool":
        content = (
            'Call the locate tool once with {"city":"Paris"}. Do not answer in words.'
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "locate",
                    "description": "Locate a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
    if mode == "image":
        # A synthetic 48 by 48 blue PNG.
        png = "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAAQUlEQVR4nO3OQQ0AMBAEofNvupWx8yBBAHf3YvYDISEhoZj9QEhISChmPxASEhKK2Q+EhISEYvYDISEhoZj9oB368AX3eWaj93YAAAAASUVORK5CYII="
        content = [
            {"type": "text", "text": "Reply in one word with the main color shown."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}},
        ]
    messages = [{"role": "user", "content": content}]
    base = (
        "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
        if endpoint == "runtime"
        else "https://bedrock-mantle.us-east-1.api.aws/v1"
    )
    model = api + "/" + os.environ["BEDROCK_TEST_MODEL"]
    url = build_chat_url(base)
    headers = build_headers(key, base)
    budget = 512 if mode == "tool" and api in {"chat", "responses"} else 128
    if mode == "list":
        ids = llm_core.list_model_ids(base, timeout=25, headers=headers)
        if not ids:
            raise ValueError("No Bedrock models")
        print("Bedrock check passed")
        return
    text = name = arguments = ""
    try:
        if stream:
            done = False
            async for event in llm_core.stream_llm(
                url,
                model,
                messages,
                headers=headers,
                tools=tools,
                max_tokens=budget,
            ):
                if event.startswith("event: error"):
                    raise ValueError(event[:350])
                for line in event.splitlines():
                    if line.strip() == "data: [DONE]":
                        done = True
                    elif line.startswith("data:"):
                        data = json.loads(line[5:])
                        if not data.get("thinking"):
                            text += data.get("delta", "")
                        for call in data.get("calls", []):
                            name = call["name"]
                            arguments = call["arguments"]
            if not done:
                raise ValueError("No completion event")
        elif tools:
            # llm_call_async returns text only. Exercise its pooled POST
            # transport directly to preserve the tool_calls array.
            response = await llm_core.httpx_post_kimi_aware_async(
                llm_core._get_http_client(),
                url,
                headers,
                json={
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "stream": False,
                    "max_tokens": budget,
                },
                timeout=45,
            )
            if not response.is_success:
                raise ValueError(f"Bedrock returned HTTP {response.status_code}")
            message = response.json()["choices"][0]["message"]
            for item in message.get("tool_calls") or []:
                call = item["function"]
                name, arguments = call["name"], call["arguments"]
        elif os.getenv("BEDROCK_TEST_SYNC") == "1":
            text = llm_core.llm_call(
                url, model, messages, headers=headers, max_tokens=budget
            )
        else:
            result = await llm_core.llm_call_async(
                url,
                model,
                messages,
                headers=headers,
                max_tokens=budget,
                max_retries=1,
            )
            text = str(result)
    finally:
        if llm_core._http_client:
            await llm_core._http_client.aclose()
    if mode == "tool":
        if name != "locate":
            raise ValueError("Expected the locate tool")
        if json.loads(arguments).get("city") != "Paris":
            raise ValueError("Unexpected tool call")
    elif (
        "blue" if mode == "image" else "ok"
    ) not in text.lower() or "<reasoning>" in text:
        raise ValueError("No expected visible answer")
    print("Bedrock check passed")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), timeout=60))
