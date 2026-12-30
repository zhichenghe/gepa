# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import math
import random
from collections.abc import Mapping

from gepa.core.state import FrontierKey, GEPAState
from gepa.gepa_utils import idxmax, remove_dominated_programs, select_program_candidate_from_pareto_front
from gepa.proposer.reflective_mutation.base import CandidateSelector


class ParetoCandidateSelector(CandidateSelector):
    def __init__(self, rng: random.Random | None):
        if rng is None:
            self.rng = random.Random(0)
        else:
            self.rng = rng

    def select_candidate_idx(self, state: GEPAState) -> int:
        assert len(state.program_full_scores_val_set) == len(state.program_candidates)
        return select_program_candidate_from_pareto_front(
            state.get_pareto_front_mapping(),
            state.per_program_tracked_scores,
            self.rng,
        )


class WeightedParetoCandidateSelector(ParetoCandidateSelector):
    """Sample a frontier key by importance, then a surviving winner uniformly.

    Pass an instance as `candidate_selection_strategy` to `gepa.optimize`.
    Keys match `state.get_pareto_front_mapping()`: by default these are validation
    IDs. For example, `weights={7: 5.0}` assigns validation ID 7 five times the
    mass of an unspecified ID, even if several candidates tie for the latter.

    Unspecified keys have weight 1. Zero excludes a key before the usual Pareto
    pruning. The usual aggregate scores still govern pruning and final ranking.
    """

    def __init__(self, weights: Mapping[FrontierKey, float] | None = None, rng: random.Random | None = None):
        super().__init__(rng)
        self.weights = dict(weights or {})
        if any(not math.isfinite(w) or w < 0 for w in self.weights.values()):
            raise ValueError("Frontier weights must be finite and non-negative")

    def select_candidate_idx(self, state: GEPAState) -> int:
        active = {
            key: front
            for key, front in state.get_pareto_front_mapping().items()
            if front and self.weights.get(key, 1.0) > 0
        }
        if not active:
            raise ValueError("At least one non-empty frontier must have positive weight")

        survivors = remove_dominated_programs(active, state.per_program_tracked_scores)
        weights = [self.weights.get(key, 1.0) for key in active]
        # Scale before summing so that even very large finite weights work.
        scale = max(weights)
        key = self.rng.choices(list(active), weights=[w / scale for w in weights], k=1)[0]
        return self.rng.choice(sorted(survivors[key]))


class CurrentBestCandidateSelector(CandidateSelector):
    def __init__(self):
        pass

    def select_candidate_idx(self, state: GEPAState) -> int:
        assert len(state.program_full_scores_val_set) == len(state.program_candidates)
        return idxmax(state.program_full_scores_val_set)


class EpsilonGreedyCandidateSelector(CandidateSelector):
    def __init__(self, epsilon: float, rng: random.Random | None):
        assert 0.0 <= epsilon <= 1.0
        self.epsilon = epsilon
        if rng is None:
            self.rng = random.Random(0)
        else:
            self.rng = rng

    def select_candidate_idx(self, state: GEPAState) -> int:
        assert len(state.program_full_scores_val_set) == len(state.program_candidates)
        if self.rng.random() < self.epsilon:
            return self.rng.randint(0, len(state.program_candidates) - 1)
        else:
            return idxmax(state.program_full_scores_val_set)


class TopKParetoCandidateSelector(CandidateSelector):
    """Pareto selection restricted to the top K programs by aggregate score."""

    def __init__(self, k: int, rng: random.Random | None):
        assert k > 0
        self.k = k
        if rng is None:
            self.rng = random.Random(0)
        else:
            self.rng = rng

    def select_candidate_idx(self, state: GEPAState) -> int:
        assert len(state.program_full_scores_val_set) == len(state.program_candidates)
        # Get top K program indices by aggregate score
        scores = state.per_program_tracked_scores
        top_k_indices = set(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.k])

        # Filter pareto front mapping to only include top K programs
        pareto_mapping = state.get_pareto_front_mapping()
        filtered_mapping = {}
        for key, prog_set in pareto_mapping.items():
            filtered = prog_set & top_k_indices
            if filtered:
                filtered_mapping[key] = filtered

        if not filtered_mapping:
            # Fallback: pick the best program overall
            return idxmax(scores)

        return select_program_candidate_from_pareto_front(filtered_mapping, scores, self.rng)
