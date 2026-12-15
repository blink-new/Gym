# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval compare` warns when the compared runs used different models besides the policy model.

Each run here records its provenance with `write_run_provenance` from its config, and rollout collection names the
policy server on each record, so the comparison reads what a real run leaves beside its rollouts.
"""

from pathlib import Path

import orjson
import pytest
from omegaconf import OmegaConf

from nemo_gym.eval.comparison.report import render_markdown
from nemo_gym.eval.comparison.runner import build_comparison_result
from nemo_gym.eval.comparison.schema import ComparisonConfig, ComparisonResult
from nemo_gym.rollouts.provenance import RunProvenance, write_run_provenance
from nemo_gym.rollouts.rollout_collection import NG_POLICY_MODEL_SERVER_KEY, _record_policy_model_server
from nemo_gym.utils.path_utils import aggregate_metrics_path_for, materialized_path_for, provenance_path_for


def _config(policy: str, *, judge: str, simulator: str, policy_server: str) -> dict:
    """A run of an agent that drives ``policy_server``, talks to a user simulator, and is graded by a judge.

    Like many shipped configs, the agent and the resources server repeat the policy's name in settings of their own.
    """

    def model_server(**settings: str) -> dict:
        kind = "vllm_model" if "model" in settings else "openai_model"
        return {"responses_api_models": {kind: {"entrypoint": "app.py", **settings}}}

    return {
        "policy_model_name": policy,
        policy_server: model_server(model=policy),
        "judge_model": model_server(openai_model=judge),
        "user_simulator": model_server(openai_model=simulator),
        "bench_agent": {
            "responses_api_agents": {
                "harness_agent": {
                    "entrypoint": "app.py",
                    "model_server": {"type": "responses_api_models", "name": policy_server},
                    "user_model_server": {"type": "responses_api_models", "name": "user_simulator"},
                    "agent_kwargs": {"model": f"openai/{policy}"},
                }
            }
        },
        "bench": {
            "resources_servers": {
                "bench": {
                    "entrypoint": "app.py",
                    "judge_model_server": {"type": "responses_api_models", "name": "judge_model"},
                    "execution": {"model_name": policy},
                }
            }
        },
    }


def _run(
    tmp_path: Path,
    name: str,
    policy: str = "policy-a",
    *,
    judge: str = "judge-j",
    simulator: str = "simulator-s",
    policy_server: str = "policy_model",
    records_name_the_policy_server: bool = True,
) -> Path:
    """Write a run's rollouts, aggregate metrics and provenance as collection does, and return its rollouts path."""
    run_dir = tmp_path / name
    run_dir.mkdir()
    rollouts = run_dir / "rollouts.jsonl"
    config = OmegaConf.create(_config(policy, judge=judge, simulator=simulator, policy_server=policy_server))
    # Collection writes the materialized inputs before it records provenance from them.
    materialized_path_for(rollouts).write_bytes(
        b"".join(orjson.dumps({"responses_create_params": {"input": f"task {n}"}}) + b"\n" for n in range(2))
    )
    write_run_provenance(rollouts, config)
    records = []
    for task_index in range(2):
        record = {"_ng_task_index": task_index, "agent_ref": {"name": "bench_agent"}, "reward": 1.0}
        _record_policy_model_server(record, config, "bench_agent")
        if not records_name_the_policy_server:
            # A run collected before records named their policy server.
            del record[NG_POLICY_MODEL_SERVER_KEY]
        records.append(record)
    rollouts.write_bytes(b"".join(orjson.dumps(record) + b"\n" for record in records))
    entry = {
        "agent_ref": {"name": "bench_agent"},
        "agent_metrics": {"mean/reward": 1.0},
        "key_metrics": {"mean/reward": 1.0},
        "group_level_metrics": [],
        "repeat_level_metrics": [],
    }
    aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps([entry]))
    return rollouts


def _compare(baseline: Path, candidate: Path) -> ComparisonResult:
    config = ComparisonConfig.model_validate(
        {"baseline_rollouts_jsonl_fpath": str(baseline), "candidate_rollouts_jsonl_fpaths": [str(candidate)]}
    )
    return build_comparison_result(config, "gym eval compare")


def test_runs_that_used_the_same_models_compare_without_a_warning_or_a_note(tmp_path) -> None:
    result = _compare(_run(tmp_path, "baseline"), _run(tmp_path, "candidate"))

    assert result.warnings == []
    assert result.notes == []


@pytest.mark.parametrize(
    ("changed", "server", "expected"),
    [
        ({"judge": "judge-k"}, "judge_model", "`judge_model`: `judge-j` in the baseline, `judge-k` in the candidate"),
        (
            {"simulator": "simulator-t"},
            "user_simulator",
            "`user_simulator`: `simulator-s` in the baseline, `simulator-t` in the candidate",
        ),
    ],
)
def test_a_different_judge_or_user_simulator_is_reported(tmp_path, changed, server, expected) -> None:
    result = _compare(_run(tmp_path, "baseline"), _run(tmp_path, "candidate", **changed))

    (warning,) = result.warnings
    assert warning == (
        "The baseline (baseline) and the candidate (candidate) used different models besides the policy model, such "
        "as a judge or a user simulator, so a change in score may come from them rather than from the policy model: "
        f"{expected}."
    )
    assert result.notes == []
    # The report shows it with the run's other warnings.
    assert f"## Warnings\n\n- {warning}" in render_markdown(result)


@pytest.mark.parametrize("records_name_the_policy_server", [True, False])
def test_a_different_policy_is_what_the_comparison_varies(tmp_path, records_name_the_policy_server) -> None:
    """The policy server, `policy_model_name`, and the agent's and resources server's copies of the policy's name."""
    baseline = _run(tmp_path, "baseline", "policy-a", records_name_the_policy_server=records_name_the_policy_server)
    candidate = _run(tmp_path, "candidate", "policy-b", records_name_the_policy_server=records_name_the_policy_server)

    result = _compare(baseline, candidate)

    assert result.warnings == []
    assert result.notes == []


def test_the_policy_is_the_model_server_the_records_name(tmp_path) -> None:
    """An agent whose policy server has another name than `policy_model` still compares its policy freely."""
    baseline = _run(tmp_path, "baseline", "policy-a", policy_server="served_checkpoint")
    candidate = _run(tmp_path, "candidate", "policy-b", policy_server="served_checkpoint")

    assert _compare(baseline, candidate).warnings == []

    # Without the records naming it, `served_checkpoint` is a model like any other.
    for rollouts in (baseline, candidate):
        rows = [orjson.loads(line) for line in rollouts.read_bytes().splitlines()]
        rollouts.write_bytes(
            b"".join(
                orjson.dumps({k: v for k, v in row.items() if k != NG_POLICY_MODEL_SERVER_KEY}) + b"\n" for row in rows
            )
        )
    (warning,) = _compare(baseline, candidate).warnings
    assert "`served_checkpoint`: `policy-a` in the baseline, `policy-b` in the candidate" in warning


def test_a_record_cut_off_mid_write_does_not_hide_the_policy_server(tmp_path) -> None:
    """A run stopped while writing its last record still names its policy server on the complete ones."""
    baseline = _run(tmp_path, "baseline", "policy-a", policy_server="served_checkpoint")
    candidate = _run(tmp_path, "candidate", "policy-b", policy_server="served_checkpoint")
    with candidate.open("ab") as lines:
        lines.write(orjson.dumps({NG_POLICY_MODEL_SERVER_KEY: "served_checkpoint", "reward": 0.0})[:-12])

    result = _compare(baseline, candidate)

    assert result.warnings == []
    assert result.notes == []


def test_a_run_kept_without_its_rollouts_still_has_its_models_checked(tmp_path) -> None:
    """With no records to name the policy server, the `policy_model` convention tells the policy model apart."""
    baseline = _run(tmp_path, "baseline", "policy-a")
    candidate = _run(tmp_path, "candidate", "policy-b", judge="judge-k")
    candidate.unlink()

    (warning,) = _compare(baseline, candidate).warnings

    assert warning.endswith(": `judge_model`: `judge-j` in the baseline, `judge-k` in the candidate.")


@pytest.mark.parametrize(
    ("provenance", "reason"),
    [
        (None, "the candidate has no provenance file ({path})"),
        (
            RunProvenance(status="unavailable", error_type="ValueError"),
            "the candidate recorded no provenance ({path} has status `unavailable`)",
        ),
        (b"{not json", "the candidate has an unreadable provenance file ({path})"),
    ],
    ids=["missing", "unavailable", "unreadable"],
)
def test_a_run_whose_provenance_cannot_say_gets_a_note_not_a_warning(tmp_path, provenance, reason) -> None:
    baseline = _run(tmp_path, "baseline")
    candidate = _run(tmp_path, "candidate", judge="judge-k")
    path = provenance_path_for(candidate)
    if provenance is None:
        path.unlink()
    elif isinstance(provenance, RunProvenance):
        path.write_text(provenance.model_dump_json())
    else:
        path.write_bytes(provenance)

    result = _compare(baseline, candidate)

    assert result.warnings == []
    (note,) = result.notes
    assert note == (
        "Could not check that the baseline (baseline) and the candidate (candidate) used the same models besides the "
        f"policy model, such as a judge or a user simulator: {reason.format(path=path)}."
    )
    assert f"## Notes\n\n- {note}" in render_markdown(result)
