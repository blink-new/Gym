# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tell when one task ID names different task content in the runs `gym eval compare` reads.

Every result of a dataset that declares a taskset records its task ID (`_ng_task_id`) and the digest of the task's
content (`_ng_digest`). The same ID with another digest means the dataset changed between the runs: a task was
edited, or a file whose rows have no ID of their own was reordered, so the ID now numbers another task.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

import orjson

from nemo_gym.config.global_config import TASK_DIGEST_KEY_NAME, TASK_ID_STAMP_KEY_NAME
from nemo_gym.eval.comparison.schema import RunFile


# A row without this field records no digest; most of an old run's rows are skipped without being parsed.
_DIGEST_FIELD = f'"{TASK_DIGEST_KEY_NAME}"'.encode()
# Tasks a warning names; it counts the rest.
EXAMPLE_LIMIT = 3


def read_task_digests(sources: Sequence[RunFile]) -> dict[tuple[str, str], set[str]]:
    """The task digests the sources' rollouts record, keyed by the taskset and task ID of each task.

    A row that records no digest or no task ID, such as a row of a run collected before results recorded digests, is
    skipped, as is a source without a readable rollouts file.
    """
    digests: dict[tuple[str, str], set[str]] = defaultdict(set)
    for source in sources:
        try:
            rollouts = source.rollouts_jsonl_fpath.open("rb")
        except OSError:
            continue
        with rollouts:
            for line in rollouts:
                if _DIGEST_FIELD not in line:
                    continue
                try:
                    row = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                task, digest = row.get(TASK_ID_STAMP_KEY_NAME), row.get(TASK_DIGEST_KEY_NAME)
                if not isinstance(task, dict) or not isinstance(digest, str):
                    continue
                taskset, task_id = task.get("taskset"), task.get("task_id")
                if isinstance(taskset, str) and isinstance(task_id, str):
                    digests[(taskset, task_id)].add(digest)
    return dict(digests)


def changed_tasks_warning(
    baseline: Mapping[tuple[str, str], set[str]],
    candidate: Mapping[tuple[str, str], set[str]],
    *,
    baseline_label: str,
    candidate_label: str,
) -> str | None:
    """A warning that counts the tasks whose ID the two sides record with different digests, or None when none do.

    Only tasks that both sides record a digest for count, so a run without digests never warns. The warning names
    at most ``EXAMPLE_LIMIT`` of the tasks.
    """
    changed = sorted(key for key in baseline.keys() & candidate.keys() if baseline[key] != candidate[key])
    if not changed:
        return None
    examples = ", ".join(f"{task_id!r} of {taskset!r}" for taskset, task_id in changed[:EXAMPLE_LIMIT])
    if len(changed) > EXAMPLE_LIMIT:
        examples += f" and {len(changed) - EXAMPLE_LIMIT} more"
    return (
        f"{len(changed)} task ID(s) name different task content (`{TASK_DIGEST_KEY_NAME}`) in the baseline "
        f"({baseline_label}) and the candidate ({candidate_label}), so their results may not compare one task: "
        f"{examples}. The dataset changed between the runs: a task was edited, or a file whose rows have no ID of "
        "their own was reordered."
    )
