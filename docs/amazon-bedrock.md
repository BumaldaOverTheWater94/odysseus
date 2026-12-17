# Amazon Bedrock

The chat UI consumes streamed tool proposals. The regular tool smoke check uses the same pooled model transport as `llm_call_async` to inspect structured calls before the text helper extracts its result. It never runs the proposed tool.

Add a model endpoint in Settings. Give it a name and use one of the
regional bases below. Replace `us-east-1` with the Region for your key
and model. Keep the base unchanged when switching APIs on a service.

| Endpoint | Base URL |
| --- | --- |
| Bedrock Runtime | `https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1` |
| Bedrock Mantle | `https://bedrock-mantle.us-east-1.api.aws/v1` |

Some Mantle models use `/openai/v1` in place of `/v1`.

## Credentials

Enter a **Bedrock API key** in the endpoint's API key field. For **AWS
credentials**, leave the key empty and have the server operator set
`ODYSSEUS_BEDROCK_IAM_REGIONS=us-east-1`. Set multiple Regions with a
comma-separated list. The server uses the AWS credential chain, including
`AWS_PROFILE`, IAM roles and temporary access keys with `AWS_SESSION_TOKEN`.
Never put AWS access keys or session tokens in the endpoint form.

An endpoint key takes precedence. The IAM list is empty by default.
Enabling a Region lets users with access to keyless Bedrock endpoints in
that Region invoke models under the server's identity. Keep these endpoints
private to trusted users and limit model permissions on the role.

## Model IDs

Pin an exact ID including the API prefix to choose a route. The model
picker shows the API so you can distinguish multiple routes to one model.
The examples below use `us-east-1`.

| Service | API | Model setting |
| --- | --- | --- |
| Runtime | InvokeModel / InvokeModelWithResponseStream | `invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Runtime | Converse / ConverseStream | `converse/us.amazon.nova-lite-v1:0` |
| Runtime | Chat Completions | `chat/openai.gpt-oss-20b-1:0` |
| Runtime | Responses | `responses/us.openai.gpt-5.4` |
| Runtime | Messages | `messages/us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Mantle | Chat Completions | `chat/openai.gpt-oss-20b` |
| Mantle | Responses | `responses/openai.gpt-oss-20b` |
| Mantle | Messages | `messages/anthropic.claude-haiku-4-5` |

For image input on Chat Completions or Responses, try `us.openai.gpt-5.4` on Runtime or `openai.gpt-5.4` on Mantle. Keep the API prefix in the model field. Mantle automatically uses `/openai/v1` for hosted GPT-5 and GPT-6 models. GPT-OSS uses `/v1` on Mantle and accepts text only.

Runtime uses Converse for unprefixed IDs by default. Unprefixed Runtime
GPT-OSS IDs use Chat Completions and other recognized OpenAI IDs use
Responses. Mantle defaults to Chat Completions. Invoke accepts Claude and
Nova payloads. Select an image- or tool-capable model when needed. Native
image input uses inline data. Responses calls set `store=false`.

Catalog access and inference permissions are separate. Discovery uses
foundation models and system profiles on Runtime and the model list on
Mantle. Pin custom inference profiles manually. A listed model may still
require access approval or an inference profile. Requests can send chat
contents, tool results and images to AWS. Cross-region profiles can route
outside the configured Region.

## Verify one request

This optional test calls a model and can incur charges. The script targets
`us-east-1`. Supply the key via `AWS_BEARER_TOKEN_BEDROCK` or enable the
server's IAM option above and unset the key. The app itself reads the key
from the saved endpoint. Use `BEDROCK_TEST_STREAM=0` for an ordinary reply,
add `BEDROCK_TEST_SYNC=1` to exercise the synchronous client, or set
`BEDROCK_TEST_MODE=tool`, `image` or `list` to check a specific capability.

```sh
BEDROCK_TEST_SURFACE=runtime-converse BEDROCK_TEST_MODEL=us.amazon.nova-lite-v1:0 \
  BEDROCK_TEST_STREAM=1 python -m scripts.bedrock_smoke
```
