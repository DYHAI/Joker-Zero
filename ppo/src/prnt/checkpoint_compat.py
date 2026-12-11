"""Shared checkpoint construction and strict inference-time metadata validation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any

from prnt.Joker_Zero_Flash.model import JokerZeroFlashNet
from prnt.Joker_Zero_Flash_Inf.model import JokerZeroFlashInfNet
from prnt.llm6_arch.model import LLMStableLoopNet
from prnt.loop_model import LoopBalatroEntityNet, LoopConfig
from prnt.model import BalatroEntityNet, ModelConfig
from prnt.Six_Tranformer_Rep.model import SixTransformerRepNet


def experiment_metadata_compatible(saved: Any, expected: dict[str, Any]) -> bool:
    """Accept the audited v7 -> v8 Voucher-capacity expansion."""
    if saved == expected:
        return True
    if not isinstance(saved, dict):
        return False
    saved_schema = saved.get("observation_schema")
    expected_schema = expected.get("observation_schema")
    if not isinstance(saved_schema, dict) or not isinstance(expected_schema, dict):
        return False
    if (
        saved.get("implementation_revision") != 3
        or expected.get("implementation_revision") != 4
        or saved_schema.get("version") != 7
        or expected_schema.get("version") != 8
        or saved_schema.get("action_dim") != 1445
        or expected_schema.get("action_dim") != 1470
    ):
        return False

    expected_layout = expected_schema.get("token_layout")
    saved_layout = saved_schema.get("token_layout")
    if not isinstance(expected_layout, dict) or not isinstance(saved_layout, dict):
        return False
    old_layout = deepcopy(expected_layout)
    old_layout["voucher"] = [72, 8]
    old_layout["booster"] = [80, 4]
    old_layout["pack"] = [84, 6]
    if saved_layout != old_layout:
        return False

    normalized = deepcopy(saved)
    if "release_version" in expected and "release_version" not in normalized:
        normalized["release_version"] = expected["release_version"]
    normalized["implementation_revision"] = expected["implementation_revision"]
    normalized_schema = normalized["observation_schema"]
    normalized_schema["version"] = expected_schema["version"]
    normalized_schema["action_dim"] = expected_schema["action_dim"]
    normalized_schema["token_layout"] = deepcopy(expected_layout)
    if "token_packing" in expected_schema:
        normalized_schema["token_packing"] = deepcopy(expected_schema["token_packing"])
    return normalized == expected


def create_policy_from_checkpoint(
    checkpoint: dict[str, Any],
    model_config: ModelConfig,
) -> BalatroEntityNet:
    """Construct the checkpoint's declared model and reject incompatible metadata.

    Tensor shapes alone are insufficient: some incompatible semantic schemas preserve every
    parameter shape. Validation therefore happens before ``load_state_dict``.
    """
    experiment = checkpoint.get("experiment_config")
    if experiment in (None, {}):
        saved_class = checkpoint.get("model_class")
        if saved_class not in (None, "BalatroEntityNet"):
            raise ValueError(
                "Checkpoint declares a non-baseline model_class without experiment_config: "
                f"{saved_class!r}"
            )
        model: BalatroEntityNet = BalatroEntityNet(model_config)
        _validate_model_config(checkpoint, model)
        return model

    if not isinstance(experiment, dict):
        raise ValueError(
            "Checkpoint experiment_config must be a dict, got "
            f"{type(experiment).__name__}"
        )

    model_class = experiment.get("model_class")
    if model_class == "LoopBalatroEntityNet":
        loop_config = _require_mapping(experiment, "loop_config", model_class)
        model = LoopBalatroEntityNet(model_config, LoopConfig(**loop_config))
    elif model_class == "SixTransformerRepNet":
        loop_config = _require_mapping(experiment, "loop_config", model_class)
        semantic_relations = _require_mapping(
            experiment,
            "semantic_relations",
            model_class,
        )
        observation_schema = experiment.get("observation_schema", {})
        token_packing = (
            observation_schema.get("token_packing", {})
            if isinstance(observation_schema, dict)
            else {}
        )
        model = SixTransformerRepNet(
            model_config,
            core_loops=int(loop_config["core_loops"]),
            injection_scale=float(loop_config["injection_scale"]),
            semantic_dim=int(semantic_relations.get("latent_dim", 8)),
            dynamic_tokens=bool(
                token_packing.get("enabled", False)
                if isinstance(token_packing, dict)
                else False
            ),
        )
    elif model_class == "JokerZeroFlashNet":
        semantic_relations = _require_mapping(
            experiment,
            "semantic_relations",
            model_class,
        )
        observation_schema = experiment.get("observation_schema", {})
        token_packing = (
            observation_schema.get("token_packing", {})
            if isinstance(observation_schema, dict)
            else {}
        )
        model = JokerZeroFlashNet(
            model_config,
            semantic_dim=int(semantic_relations.get("latent_dim", 8)),
            dynamic_tokens=bool(
                token_packing.get("enabled", False)
                if isinstance(token_packing, dict)
                else False
            ),
        )
    elif model_class == "JokerZeroFlashInfNet":
        semantic_relations = _require_mapping(
            experiment,
            "semantic_relations",
            model_class,
        )
        observation_schema = experiment.get("observation_schema", {})
        token_packing = (
            observation_schema.get("token_packing", {})
            if isinstance(observation_schema, dict)
            else {}
        )
        model = JokerZeroFlashInfNet(
            model_config,
            semantic_dim=int(semantic_relations.get("latent_dim", 8)),
            dynamic_tokens=bool(
                token_packing.get("enabled", False)
                if isinstance(token_packing, dict)
                else False
            ),
        )
    elif model_class == "LLMStableLoopNet":
        loop_config = _require_mapping(experiment, "loop_config", model_class)
        model = LLMStableLoopNet(
            model_config,
            core_loops=int(loop_config["core_loops"]),
            injection_scale=float(loop_config["injection_scale"]),
        )
    else:
        raise ValueError(f"Unsupported checkpoint model_class: {model_class!r}")

    _validate_model_config(checkpoint, model)
    _validate_experiment_metadata(checkpoint, model)
    return model


def _require_mapping(
    payload: dict[str, Any],
    key: str,
    model_class: str,
) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(
            f"Checkpoint {model_class} requires a dict experiment_config[{key!r}], "
            f"got {type(value).__name__}"
        )
    return value


def _validate_model_config(
    checkpoint: dict[str, Any],
    model: BalatroEntityNet,
) -> None:
    saved = checkpoint.get("model_config")
    if not isinstance(saved, dict):
        raise ValueError(
            f"Checkpoint {type(model).__name__} is missing a dict model_config"
        )
    expected = asdict(model.cfg)
    for field, expected_value in expected.items():
        # BF16 is an execution choice for the training copy and is deliberately disabled for
        # CPU live/replay inference. It does not change parameter shapes or model semantics.
        if field == "use_bf16_trunk":
            continue
        # Legacy baseline checkpoints may omit fields that equal ModelConfig defaults. Their
        # parameter shapes are still checked by load_state_dict; fields that were persisted are
        # compared strictly.
        if field in saved and saved[field] != expected_value:
            raise ValueError(
                f"Checkpoint model_config mismatch at {field!r}: "
                f"saved={saved.get(field)!r}, expected={expected_value!r}"
            )


def _validate_experiment_metadata(
    checkpoint: dict[str, Any],
    model: BalatroEntityNet,
) -> None:
    saved = checkpoint.get("experiment_config")
    expected = model.experiment_config

    saved_class = saved.get("model_class")
    expected_class = expected["model_class"]
    if saved_class != expected_class:
        raise ValueError(
            "Checkpoint experiment_config model_class mismatch: "
            f"saved={saved_class!r}, expected={expected_class!r}"
        )
    top_level_class = checkpoint.get("model_class")
    if top_level_class is not None and top_level_class != expected_class:
        raise ValueError(
            f"Checkpoint model_class mismatch: saved={top_level_class!r}, "
            f"expected={expected_class!r}"
        )

    if experiment_metadata_compatible(saved, expected):
        return

    for field, expected_value in expected.items():
        # model_config is validated separately; the CPU copy intentionally differs in BF16.
        if field == "model_config":
            continue
        saved_value = saved.get(field)
        if saved_value != expected_value:
            raise ValueError(
                f"Checkpoint experiment_config mismatch at {field!r}: "
                f"saved={saved_value!r}, expected={expected_value!r}"
            )
