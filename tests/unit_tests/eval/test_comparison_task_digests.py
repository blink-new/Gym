# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gym eval compare` warns when one task ID names different task content in the two runs.

Each run here is collated from its own dataset file and its results are stamped by rollout collection, so the task
IDs and digests the comparison reads are the ones a real run records.
"""

from pathlib import Path

import orjson
from omegaconf import OmegaConf

from nemo_gym.config.global_config import TASK_DIGEST_KEY_NAME, GlobalConfigDictParser
from nemo_gym.data.dataset_preparation import TrainDataProcessor
from nemo_gym.eval.comparison.loading import load_agg_metrics_file
from nemo_gym.eval.comparison.runner import build_comparison_result
from nemo_gym.eval.comparison.schema import ComparisonConfig
from nemo_gym.eval.comparison.task_digests import changed_tasks_warning, read_task_digests
from nemo_gym.rollouts.rollout_collection import (
    RolloutCollectionConfig,
    RolloutCollectionHelper,
    _CompletedRollout,
    _stamp_collector_fields,
)
from nemo_gym.utils.path_utils import aggregate_metrics_path_for


QUESTIONS = [{"question": f"What is {n}+{n}?", "expected_answer": str(2 * n)} for n in range(3)]


def _run(tmp_path: Path, name: str, rows: list[dict], *, template: str = "Q: {question}", digests: bool = True) -> str:
    """Collate ``rows`` as a benchmark of taskset ``math``, record a result for each, and write the run's files."""
    run_dir = tmp_path / name
    run_dir.mkdir()
    source = run_dir / "source.jsonl"
    source.write_text("".join(orjson.dumps(row).decode() + "\n" for row in rows))
    prompt = run_dir / "prompt.yaml"
    prompt.write_text(f"user: '{template}'\n")
    dataset = {
        "name": "math",
        "type": "benchmark",
        "jsonl_fpath": str(source),
        "prepare_script": "prepare.py",
        "prompt_config": str(prompt),
        "taskset": "math",
    }
    configs = GlobalConfigDictParser().filter_for_server_instance_configs(
        OmegaConf.create(
            {
                "resources": {
                    "resources_servers": {"math": {"entrypoint": "app.py", "domain": "math", "datasets": [dataset]}}
                }
            }
        )
    )
    (collated,) = TrainDataProcessor()._collate_samples_single_type(
        "benchmark", configs, task_data_validation="off", output_dir=run_dir / "prepared"
    )
    loaded = RolloutCollectionHelper()._preprocess_rows_from_config(
        RolloutCollectionConfig(input_jsonl_fpath=str(collated), output_jsonl_fpath="unused")
    )
    records = []
    for row in loaded:
        record = {"reward": 1.0}
        _stamp_collector_fields(_CompletedRollout(row=row, result=record, rollout_latency_ms=None), record)
        if not digests:
            # A run collected before results recorded the digest.
            del record[TASK_DIGEST_KEY_NAME]
        records.append(record)
    rollouts = run_dir / "rollouts.jsonl"
    rollouts.write_bytes(b"".join(orjson.dumps(record) + b"\n" for record in records))
    entry = {
        "agent_ref": {"name": "agent"},
        "agent_metrics": {"mean/reward": 1.0},
        "key_metrics": {"mean/reward": 1.0},
        "group_level_metrics": [],
        "repeat_level_metrics": [],
    }
    aggregate_metrics_path_for(rollouts).write_bytes(orjson.dumps([entry]))
    return str(rollouts)


def _digest_warnings(baseline: str, candidate: str) -> list[str]:
    config = ComparisonConfig.model_validate(
        {"baseline_rollouts_jsonl_fpath": baseline, "candidate_rollouts_jsonl_fpaths": [candidate]}
    )
    result = build_comparison_result(config, "gym eval compare")
    return [warning for warning in result.warnings if TASK_DIGEST_KEY_NAME in warning]


def _prompts(rollouts: str) -> list[object]:
    collated = Path(rollouts).parent / "prepared" / "source_prepare.jsonl"
    return [orjson.loads(line)["responses_create_params"]["input"] for line in collated.read_bytes().splitlines()]


def test_one_task_under_another_prompt_template_is_the_same_task(tmp_path) -> None:
    baseline = _run(tmp_path, "baseline", QUESTIONS, template="Q: {question}")
    candidate = _run(tmp_path, "candidate", QUESTIONS, template="Answer briefly. {question}")

    assert _prompts(baseline) != _prompts(candidate)
    assert _digest_warnings(baseline, candidate) == []


def test_a_reordered_file_without_task_ids_is_reported(tmp_path) -> None:
    """Rows without an ID of their own are numbered by their line, so after reordering an ID names another task."""
    baseline = _run(tmp_path, "baseline", QUESTIONS)
    candidate = _run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0], QUESTIONS[2]])

    [warning] = _digest_warnings(baseline, candidate)
    assert warning.startswith("2 task ID(s) name different task content")
    assert "(baseline) and the candidate (candidate)" in warning
    assert "'0' of 'math', '1' of 'math'." in warning


def test_a_fixed_answer_is_reported(tmp_path) -> None:
    """The digest covers the answer key: a task whose answer was fixed keeps its ID and changes its content."""
    rows = [question | {"task_id": f"q{n}"} for n, question in enumerate(QUESTIONS)]
    baseline = _run(tmp_path, "baseline", rows)
    candidate = _run(tmp_path, "candidate", [rows[0], rows[1] | {"expected_answer": "3"}, rows[2]])

    assert _prompts(baseline) == _prompts(candidate)
    [warning] = _digest_warnings(baseline, candidate)
    assert warning.startswith("1 task ID(s) name different task content") and "'q1' of 'math'." in warning


def test_a_run_without_digests_is_not_checked(tmp_path) -> None:
    """A run collected before results recorded digests gives no warning, even against a changed dataset."""
    baseline = _run(tmp_path, "baseline", QUESTIONS, digests=False)
    candidate = _run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0], QUESTIONS[2]])

    assert _digest_warnings(baseline, candidate) == []
    assert _digest_warnings(candidate, baseline) == []


def test_lines_that_name_no_task_and_its_digest_are_skipped(tmp_path) -> None:
    """Only a record with both a task ID and a digest counts; the rest of the run is still read."""
    rollouts = Path(_run(tmp_path, "run", QUESTIONS))
    source = load_agg_metrics_file(str(rollouts), role="baseline")
    digests = read_task_digests([source])
    assert set(digests) == {("math", "0"), ("math", "1"), ("math", "2")}

    with rollouts.open("ab") as lines:
        # A record with a digest but no task ID, a line that is not a record, and a last record cut off mid-write.
        lines.write(orjson.dumps({TASK_DIGEST_KEY_NAME: "f" * 64, "reward": 0.0}) + b"\n")
        lines.write(orjson.dumps([TASK_DIGEST_KEY_NAME]) + b"\n")
        lines.write(
            orjson.dumps({"_ng_task_id": {"taskset": "math", "task_id": "9"}, TASK_DIGEST_KEY_NAME: "e" * 64})[:-20]
        )

    assert read_task_digests([source]) == digests


def test_a_run_whose_rollouts_are_gone_records_no_digests(tmp_path) -> None:
    """A run kept only as its aggregate metrics is compared without the check, as a run before digests is."""
    baseline = _run(tmp_path, "baseline", QUESTIONS)
    candidate = _run(tmp_path, "candidate", [QUESTIONS[1], QUESTIONS[0], QUESTIONS[2]])
    Path(candidate).unlink()

    assert read_task_digests([load_agg_metrics_file(candidate, role="candidate")]) == {}
    assert _digest_warnings(baseline, candidate) == []


def test_the_warning_names_a_few_tasks_and_counts_the_rest() -> None:
    baseline = {("math", str(n)): {"a"} for n in range(5)}
    candidate = {("math", str(n)): {"b"} for n in range(5)} | {("math", "new"): {"c"}}

    warning = changed_tasks_warning(baseline, candidate, baseline_label="b", candidate_label="c")

    assert warning is not None and warning.startswith("5 task ID(s)")
    assert "'0' of 'math', '1' of 'math', '2' of 'math' and 2 more." in warning
