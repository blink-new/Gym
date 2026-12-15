# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tell when the runs `gym eval compare` reads used different models besides the policy model.

A judge or a user simulator is a setting of the run, not of its taskset. Each run's provenance file records the models
its config names (`RunProvenance.models`), so two runs of one taskset compare their policies only when those other
models match as well.
"""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import orjson
from pydantic import ValidationError

from nemo_gym.config.global_config import (
    AGENT_SERVER_TYPE_KEY_NAME,
    MODEL_SERVER_TYPE_KEY_NAME,
    POLICY_MODEL_KEY_NAME,
    POLICY_MODEL_NAME_KEY_NAME,
)
from nemo_gym.eval.comparison.schema import RunFile
from nemo_gym.rollouts.provenance import TOP_LEVEL_PATH, RunProvenance
from nemo_gym.utils.path_utils import provenance_path_for


# The model server a record's agent called as its policy, as rollout collection records it on every record. Spelled
# out rather than imported, as the run health report does, because importing it loads all of rollout collection.
POLICY_MODEL_SERVER_KEY = "ng_policy_model_server"
_POLICY_MODEL_SERVER_FIELD = f'"{POLICY_MODEL_SERVER_KEY}"'.encode()


@dataclass(frozen=True)
class SideModels:
    """The models one side of a comparison used besides its policy, or why its provenance cannot say.

    ``models`` maps each model server to the models its settings name. A model set at the top level of the config,
    such as `judge_model_name`, is keyed by its setting instead.
    """

    models: dict[str, frozenset[str]] = field(default_factory=dict)
    unknown_reason: str | None = None


def _policy_model_servers(sources: Sequence[RunFile]) -> set[str]:
    """The model servers the sources' records name as their policy, else the `policy_model` convention."""
    servers: set[str] = set()
    for source in sources:
        try:
            rollouts = source.rollouts_jsonl_fpath.open("rb")
        except OSError:
            continue
        with rollouts:
            for line in rollouts:
                if _POLICY_MODEL_SERVER_FIELD not in line:
                    continue
                try:
                    row = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                server = row.get(POLICY_MODEL_SERVER_KEY) if isinstance(row, dict) else None
                if isinstance(server, str) and server:
                    servers.add(server)
    # Records collected before collection named the policy server follow the convention, as the run health report does.
    return servers or {POLICY_MODEL_KEY_NAME}


def _models_besides_policy(provenance: RunProvenance, policy_servers: set[str]) -> Iterator[tuple[str, str]]:
    """Each model the provenance records outside the policy, with the model server or top-level setting naming it.

    The policy's models are the settings of the model servers in ``policy_servers``, `policy_model_name` wherever it is
    set, and an agent server's own settings, which name the model the agent drives. Outside model servers, a setting
    that repeats one of the policy's models is the policy's too, such as a resources server that runs the policy.
    """

    def server_and_kind(path: str) -> tuple[str, str | None]:
        parts = path.split(".")
        return parts[0], parts[1] if len(parts) > 1 else None

    policy = {
        value
        for path, settings in provenance.models.items()
        for key, value in settings.items()
        if key == POLICY_MODEL_NAME_KEY_NAME or server_and_kind(path)[0] in policy_servers
    }
    for path, settings in provenance.models.items():
        server, kind = server_and_kind(path)
        if server in policy_servers or kind == AGENT_SERVER_TYPE_KEY_NAME:
            continue
        for key, value in settings.items():
            if key == POLICY_MODEL_NAME_KEY_NAME or (kind != MODEL_SERVER_TYPE_KEY_NAME and value in policy):
                continue
            yield (key if path == TOP_LEVEL_PATH else server), value


def read_side_models(sources: Sequence[RunFile]) -> SideModels:
    """The models the sources of one side used besides the policy model, read from each source's provenance file."""
    policy_servers = _policy_model_servers(sources)
    models: dict[str, set[str]] = defaultdict(set)
    for source in sources:
        path = provenance_path_for(source.rollouts_jsonl_fpath)
        try:
            provenance = RunProvenance.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return SideModels(unknown_reason=f"has no provenance file ({path})")
        except (OSError, ValidationError):
            return SideModels(unknown_reason=f"has an unreadable provenance file ({path})")
        if provenance.status != "available":
            return SideModels(unknown_reason=f"recorded no provenance ({path} has status `{provenance.status}`)")
        for name, model in _models_besides_policy(provenance, policy_servers):
            models[name].add(model)
    return SideModels(models={name: frozenset(values) for name, values in models.items()})


def _named(models: frozenset[str] | None) -> str:
    return ", ".join(f"`{model}`" for model in sorted(models)) if models else "none"


def different_models_check(
    baseline: SideModels, candidate: SideModels, *, baseline_label: str, candidate_label: str
) -> tuple[str | None, str | None]:
    """A warning when the two sides used different models besides the policy model, and a note when a side cannot tell.

    Returns ``(warning, note)``; both are None when the sides used the same models.
    """
    sides = f"the baseline ({baseline_label}) and the candidate ({candidate_label})"
    unknown = [
        f"the {role} {side.unknown_reason}"
        for role, side in (("baseline", baseline), ("candidate", candidate))
        if side.unknown_reason is not None
    ]
    if unknown:
        return None, (
            f"Could not check that {sides} used the same models besides the policy model, such as a judge or a user "
            f"simulator: {'; '.join(unknown)}."
        )
    differences = [
        f"`{name}`: {_named(baseline.models.get(name))} in the baseline, {_named(candidate.models.get(name))} in the "
        "candidate"
        for name in sorted(baseline.models.keys() | candidate.models.keys())
        if baseline.models.get(name) != candidate.models.get(name)
    ]
    if not differences:
        return None, None
    return (
        f"The baseline ({baseline_label}) and the candidate ({candidate_label}) used different models besides the "
        "policy model, such as a judge or a user simulator, so a change in score may come from them rather than from "
        f"the policy model: {'; '.join(differences)}."
    ), None
