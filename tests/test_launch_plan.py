# The launch plan's declared vocabulary: unset reads None, unknown raises.
#
# The phases bind the plan's names between them (see launch_plan.py); the vocabulary is
# what turns a typo'd access into an error at the access instead of a silently-None read
# or a silently-created attribute. These tests pin the contract itself, not the
# vocabulary's contents -- the launch tests are what would catch a missing name, the
# first time a launch reaches it.
from __future__ import annotations

import copy

import pytest

from pygpgpu.kernel.decorator.launch_plan import LaunchPlan


def test_an_unset_declared_name_reads_none():
    """The phase-before-me contract: a name the earlier phase did not produce is None."""
    plan = LaunchPlan()
    assert plan.backend is None


def test_a_name_outside_the_vocabulary_raises_on_read_and_write():
    """The typo protection: neither direction invents state any more."""
    plan = LaunchPlan()
    with pytest.raises(AttributeError, match="vocabulary"):
        plan.bakend
    with pytest.raises(AttributeError, match="vocabulary"):
        plan.bakend = 1


def test_a_declared_name_round_trips():
    plan = LaunchPlan()
    plan.cache_key = "abc"
    assert plan.cache_key == "abc"


def test_dunder_probes_still_raise_for_the_copy_machinery():
    """copy.deepcopy probes `__deepcopy__` and must see the AttributeError, not a None."""
    plan = LaunchPlan()
    with pytest.raises(AttributeError):
        plan.__deepcopy__
    assert copy.deepcopy(plan).backend is None
