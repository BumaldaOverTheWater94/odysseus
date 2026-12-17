# AWS Bedrock provider

The canonical vendor is `bedrock`. The reader accepts an explicit vendor
or endpoint kind. Network routing also requires a recognized regional
HTTPS host and API base. See the [setup guide](../../docs/amazon-bedrock.md).

## Catalog and identity

Runtime uses the Bedrock 2023-04-20 control plane.
[ListFoundationModels](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_ListFoundationModels.html)
supplies `modelSummaries`, including `modelId`, `inputModalities`,
`outputModalities` and `responseStreamingSupported`. The picker asks
for text output. If allowed, [ListInferenceProfiles](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_ListInferenceProfiles.html)
adds system-defined profiles. A profile inherits capabilities only if
every destination points to the same exact foundation model ID in the
catalog, including its version. Missing or mixed destinations stay unknown.
An inference profile and a foundation model have separate identities.
The model resolver never uses a basename match to substitute one for the other.

Mantle returns a `data` array from `/v1/models`. Identity alone makes no
capability claims. The reader accepts reported input/output modalities.
Neither model names nor provider labels establish tool or JSON support.

## Runtime

The transport selects the wire format from the pinned model's API prefix.
It signs the final method, URL and body. AWS session credentials are
resolved in the server process for explicitly allowed Regions only. Each
attempt uses current credentials. Endpoints with a key use that key.
Only regional services are eligible for signing. Private DNS targets use
the existing outbound address policy and redirects stay disabled.

Invoke supports the Claude and Nova request bodies. Converse and Invoke
streams arrive in AWS event frames. The remaining APIs use SSE. The
adapter returns normal Chat Completions deltas to the existing parser.
An interrupted tool call cannot dispatch partial JSON. The model and Region
determine availability, media support and individual sampling controls.

See `tests/test_bedrock.py` for endpoint matching, temporary-session signing,
model probing and exact capability joins. `tests/test_bedrock_wire.py`
exercises the request codecs, image and tool history, and split stream frames.
