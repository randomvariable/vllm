# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A YaRN draft whose rotary cache covers the target takes the target's length."""

from types import SimpleNamespace

import pytest

from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    resolve_draft_max_model_len,
)


def _draft(max_model_len: int, rope_parameters: dict) -> SimpleNamespace:
    return SimpleNamespace(
        max_model_len=max_model_len,
        hf_text_config=SimpleNamespace(rope_parameters=rope_parameters),
    )


def _yarn(original: int, factor: float) -> dict:
    return {
        "rope_type": "yarn",
        "original_max_position_embeddings": original,
        "factor": factor,
    }


@pytest.mark.parametrize(
    ("rope", "shares", "expected"),
    [
        # YaRN cache (262144 * 4) covers the 1M target: take the target's length.
        (_yarn(262144, 4.0), True, 1048576),
        # YaRN cache (262144 * 2) falls short: keep the draft's own length.
        (_yarn(262144, 2.0), True, 262144),
        # A draft with its own positional space keeps its length.
        (_yarn(262144, 4.0), False, 262144),
        # Non-YaRN drafts are handled by max_position_embeddings instead.
        ({"rope_type": "default"}, True, 262144),
    ],
)
def test_draft_max_model_len(rope, shares, expected):
    draft = _draft(262144, rope)
    assert (
        resolve_draft_max_model_len(
            draft,
            target_max_model_len=1048576,
            spec_max_model_len=None,
            shares_target_positions=shares,
        )
        == expected
    )


def test_explicit_speculative_max_model_len_still_wins():
    draft = _draft(262144, _yarn(262144, 4.0))
    assert (
        resolve_draft_max_model_len(
            draft,
            target_max_model_len=1048576,
            spec_max_model_len=131072,
            shares_target_positions=True,
        )
        == 131072
    )
