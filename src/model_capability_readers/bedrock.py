"""Bedrock catalog reader for the AWS 2023-04-20 control-plane API and Mantle v1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src import model_capabilities as mc
from src.model_capability_readers.base import (
    VENDOR_BEDROCK,
    ModelCapabilityRecord,
    as_list,
    as_mapping,
    build_capability,
    compact_str,
    family_from_modalities,
    modalities_from_value,
    stable_model_id_for,
)

vendor = VENDOR_BEDROCK
CATALOG_VERSION = "2023-04-20"


def _capability(raw: Mapping[str, Any]) -> mc.ModelCapability:
    inputs = modalities_from_value(
        raw.get("inputModalities") or raw.get("input_modalities")
    )
    outputs = modalities_from_value(
        raw.get("outputModalities") or raw.get("output_modalities")
    )
    if not inputs and not outputs:
        return mc.unknown_capability(
            source=mc.SOURCE_PROVIDER_READER, confidence=mc.CONFIDENCE_UNKNOWN
        )
    caps = []
    if mc.MODALITY_IMAGE in inputs and mc.MODALITY_TEXT in outputs:
        caps.append(mc.CAP_VISION)
    if raw.get("responseStreamingSupported") is True:
        caps.append(mc.CAP_STREAMING)
    return build_capability(
        family=family_from_modalities(inputs, outputs),
        input_modalities=inputs,
        output_modalities=outputs,
        capabilities=caps,
    )


def records_from_payload(
    payload: Mapping[str, Any],
    *,
    endpoint_id: Any = "",
    base_url: Any = "",
) -> tuple[ModelCapabilityRecord, ...]:
    """Join system profiles only when every destination identifies the same model."""
    if payload.get("catalogVersion", CATALOG_VERSION) != CATALOG_VERSION:
        return ()
    records = []
    models: dict[str, mc.ModelCapability] = {}

    def add(
        model_id: str, raw: Mapping[str, Any], capability: mc.ModelCapability
    ) -> None:
        if not model_id:
            return
        records.append(
            ModelCapabilityRecord(
                vendor=vendor,
                model_id=model_id,
                display_name=compact_str(
                    raw.get("modelName")
                    or raw.get("inferenceProfileName")
                    or raw.get("name")
                ),
                stable_model_id=stable_model_id_for(
                    vendor, model_id, endpoint_id=endpoint_id, base_url=base_url
                ),
                capability=capability,
                raw=raw,
            )
        )

    for item in as_list(payload.get("modelSummaries")):
        raw = as_mapping(item)
        identity = compact_str(raw.get("modelId"))
        if identity:
            models[identity] = _capability(raw)
            add(identity, raw, models[identity])
    for item in as_list(payload.get("inferenceProfileSummaries")):
        raw = as_mapping(item)
        identity = compact_str(raw.get("inferenceProfileId"))
        destinations = {
            compact_str(as_mapping(entry).get("modelArn")).partition(
                ":foundation-model/"
            )[2]
            for entry in as_list(raw.get("models"))
        }
        target = next(iter(destinations)) if len(destinations) == 1 else ""
        add(identity, raw, models[target] if target in models else _capability({}))
    for item in as_list(payload.get("data")):
        raw = as_mapping(item)
        add(compact_str(raw.get("id")), raw, _capability(raw))
    return tuple(records)
