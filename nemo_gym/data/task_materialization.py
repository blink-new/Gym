# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrap flat dataset rows with environment-neutral task identity."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import JsonValue

from nemo_gym.config.global_config import (
    AGENT_REF_KEY_NAME,
    SKILLS_REF_KEY_NAME,
    TASK_ID_STAMP_KEY_NAME,
    TASK_INDEX_KEY_NAME,
    TASK_SOURCE_KEY_NAME,
)
from nemo_gym.core.episode_types import TaskId, is_materialized_task_row


# Row fields that hold a task's own id, in precedence order.
TASK_ID_FIELDS = ("task_id", "problem_id", "instance_id")
# Top-level row fields that route a row or count its rollouts, not part of the task.
ROUTING_FIELDS = (AGENT_REF_KEY_NAME, TASK_SOURCE_KEY_NAME, SKILLS_REF_KEY_NAME, "_rowidx")


def require_row_in_taskset(row: Mapping[str, JsonValue], taskset: str) -> None:
    """Refuse an already materialized row that names another taskset than the one its dataset declares."""
    named = row["task_id"].get("taskset")
    if named != taskset:
        raise ValueError(f"task_id.taskset {named!r} differs from the dataset taskset {taskset!r}")


def canonical_json(value: JsonValue) -> bytes:
    """A JSON value as bytes that depend only on its content: sorted keys, no whitespace, UTF-8."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _digest(value: JsonValue) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _task_input(row: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """A flat row's task fields: everything but routing and Gym's ``_ng_*`` bookkeeping."""
    return {key: value for key, value in row.items() if key not in ROUTING_FIELDS and not key.startswith("_ng_")}


def task_digest(row: Mapping[str, JsonValue]) -> str:
    """The SHA-256, in hex, of a flat row's task fields as canonical JSON (sorted keys, no whitespace, UTF-8).

    Every task field counts, the answer key and other verifier fields included, so the digest changes whenever the
    task does; routing fields and Gym's ``_ng_*`` bookkeeping do not. It checks a task's version and does not name
    the task. Collation takes it before a prompt template fills in the prompt, so one task keeps its digest under
    another template.
    """
    return _digest(_task_input(row))


def _is_position(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def carried_task_id(row: Mapping[str, JsonValue]) -> str | None:
    """The task ID a flat row carries, or None when it carries none.

    In order: the ``_ng_task_id`` collation recorded on it, its first of ``TASK_ID_FIELDS``, its ``_ng_task_index``.
    """
    recorded = row.get(TASK_ID_STAMP_KEY_NAME)
    if isinstance(recorded, Mapping) and isinstance(recorded.get("task_id"), str) and recorded["task_id"]:
        return recorded["task_id"]
    task_id = next((str(row[key]) for key in TASK_ID_FIELDS if row.get(key) is not None), None)
    if task_id is not None:
        return task_id
    index = row.get(TASK_INDEX_KEY_NAME)
    return str(index) if _is_position(index) else None


def flat_row_task_id(row: Mapping[str, JsonValue], *, task_index: int | None = None) -> str:
    """The task ID of a flat row: the one it carries (``carried_task_id``), else ``task_index``.

    Collation passes the row's position in its own source file, counted before repeats, and records the result on a
    taskset's row as ``_ng_task_id``. Rollout collection, the trajectory, agents and recovery call this without a
    position, so they read the recorded ID instead of deriving another.

    Raises:
        ValueError: The row carries no task ID and ``task_index`` is not a non-negative integer.
    """
    task_id = carried_task_id(row)
    if task_id is not None:
        return task_id
    if not _is_position(task_index):
        raise ValueError("A flat row without a task ID requires a non-negative task_index")
    return str(task_index)


def materialize_task(
    row: Mapping[str, JsonValue], *, taskset: str, task_index: int | None = None
) -> dict[str, JsonValue]:
    """Preserve legacy task identity and task fields without embedding runtime routing.

    The task ID is ``flat_row_task_id``. Collation passes the row's position in its own source file, counted before
    repeats, so a row without an ID of its own keeps its ID when other datasets are added, removed or reordered;
    reordering its own file changes it. Prepared source files are never modified by this conversion.
    """
    if "task_input" in row or isinstance(row.get("task_id"), Mapping):
        raise ValueError("Expected a flat dataset row, not an already materialized task")
    task_id = flat_row_task_id(row, task_index=task_index)
    return {
        "task_id": TaskId(taskset=taskset, task_id=task_id).model_dump(mode="json"),
        "task_input": _task_input(row),
    }


@dataclass
class TaskIdCheck:
    """Checks that each task ID of a taskset names one task.

    Copies of one row, such as a prepared benchmark's repeats, share their ID. Two different rows that share one (the
    same row number in two files of one taskset without IDs of their own, say) are reported, as is a row without an
    ID. Rows are compared by their task fields, without routing and ``_ng_*`` bookkeeping; a materialized row by its
    task input. Collation reports what the check finds as a warning and never refuses the datasets.
    """

    # (taskset, task ID) -> digest of the task's fields and the (source, line) of its first row.
    _first_rows: dict[tuple[str, str], tuple[str, tuple[str, int]]] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def add(self, row: Mapping[str, JsonValue], *, taskset: str, source: str, line: int) -> None:
        """Record one row of ``taskset``, read from line ``line`` (1-based) of ``source``."""
        if is_materialized_task_row(row):
            task_id, task = row["task_id"].get("task_id"), row["task_input"]
        else:
            task_id, task = carried_task_id(row), _task_input(row)
        if not isinstance(task_id, str) or not task_id:
            self.missing.append(f"taskset {taskset!r}: {source} line {line} has no task ID")
            return
        digest = _digest(task)
        first_digest, (first_source, first_line) = self._first_rows.setdefault(
            (taskset, task_id), (digest, (source, line))
        )
        if first_digest != digest:
            self.conflicts.append(
                f"taskset {taskset!r}: task ID {task_id!r} names different rows, "
                f"{first_source} line {first_line} and {source} line {line}"
            )

    def report(self, *, limit: int = 10) -> str | None:
        """What the check found, at most ``limit`` cases of each kind, or None when every task ID names one task."""
        if not self.conflicts and not self.missing:
            return None
        lines = []
        if self.conflicts:
            lines.append(
                f"{len(self.conflicts)} task ID(s) name more than one task, so their results share an ID and a "
                "reader that joins runs on it mixes these tasks. A row without an ID of its own is numbered by its "
                "line in its own file, so files of one taskset share numbers: give the rows a task_id, or drop the "
                "duplicate."
            )
            lines.extend(f"  {conflict}" for conflict in self.conflicts[:limit])
        if self.missing:
            lines.append(f"{len(self.missing)} row(s) have no task ID.")
            lines.extend(f"  {missing}" for missing in self.missing[:limit])
        return "\n".join(lines)
