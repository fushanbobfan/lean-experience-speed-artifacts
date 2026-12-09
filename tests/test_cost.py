"""Cost is the number of tactic calls actually made, up to and including the accepted closing call."""

from __future__ import annotations

import dataclasses

import pytest

from experience_speed.checks import CostError, check_exact_calls
from experience_speed.search import levin_tree_search
from fake_env import guided_policy, make_env


def test_calls_match_the_trace():
    result = levin_tree_search(make_env(), guided_policy, budget=50)
    check_exact_calls(result)
    env = make_env()
    levin_tree_search(env, guided_policy, budget=50)
    assert len(env.calls) == result.calls


def test_candidate_list_length_is_rejected():
    """A planted defect: the upstream harness's `candidates` field, which counts the whole candidate list of the
    expansion that finds the proof, including the candidates after the closing one."""
    result = levin_tree_search(make_env(), guided_policy, budget=50)
    closing_path = result.proof[:-1]
    candidates = list(guided_policy(result.goals_of[closing_path]))
    unused = len(candidates) - 1 - candidates.index(result.proof[-1])
    assert unused > 0
    inflated = dataclasses.replace(result, calls_at_proof=result.calls_at_proof + unused,
                                   calls=result.calls + unused)
    with pytest.raises(CostError):
        check_exact_calls(inflated)
