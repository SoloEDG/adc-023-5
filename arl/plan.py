"""Externally fixed plans and the uninterrupted golden reference.

The plan is generated once, deterministically, from an uninterrupted local
rollout and then frozen.  It fixes, for the whole experiment:

* ``switch_plans[actor][global_step]`` -- the published policy version every
  logical action must behave under (constant inside each fragment),
* ``batches`` -- fragment identities and their submission order for every
  learner round,
* ``policies`` -- every published policy snapshot, by version,
* ``golden`` -- every fragment, per-step target/advantage, gradient, train
  state (theta + momentum) and policy version of the failure-free run.

Takeover runs are only allowed to replay this plan; they never choose batch
members or behavior versions themselves.
"""
from dataclasses import dataclass
from .sampling import RecoverableActor
from .learner import TrainState, update
from .publication import Publisher


@dataclass(frozen=True)
class ExternalPlan:
    seed: int
    actors: int
    episodes: int
    horizon: int
    switch_plans: tuple            # tuple[tuple[int, ...], ...] per actor
    batches: tuple                 # tuple[tuple[identity, ...], ...]
    policies: tuple                # tuple[Policy, ...] indexed by version
    golden_fragments: tuple        # tuple[tuple[Fragment, ...], ...] per round
    golden_results: tuple          # learner Result tuples per round
    golden_states: tuple           # TrainState after each round
    golden_behavior: tuple         # per round tuple of behavior versions

    def policy(self, version):
        return self.policies[version]

    def total_steps(self, actor):
        return len(self.switch_plans[actor])


def build_external_plan(seed=25, actors=4, episodes=40, horizon=64):
    """Deterministic failure-free rollout that freezes the whole protocol."""
    collectors = [RecoverableActor(a, switch_plan=(), horizon=horizon)
                  for a in range(actors)]
    # Per-actor step version cursors; plans extend as fragments are produced.
    step_versions = [[] for _ in range(actors)]
    state = TrainState()
    publisher = Publisher(state.policy)
    policies = [state.policy]
    batches, golden_fragments, golden_results, golden_states = [], [], [], []
    golden_behavior = []
    round_index = 0
    while any(c.episode < episodes for c in collectors):
        # Genuine behavior lag: even rounds use the newest snapshot, odd
        # rounds deliberately use the previous one (off-policy V-trace).
        if round_index % 2 == 0:
            chosen = publisher.snapshot()
        else:
            chosen = previous
        previous = publisher.snapshot()
        round_fragments = []
        for a, collector in enumerate(collectors):
            if collector.episode >= episodes:
                continue
            # Freeze the behavior version for every step of this fragment.
            before = collector.global_step
            for _ in range(horizon):
                step_versions[a].append(chosen.version)
            # The actor validates each step against its own plan cursor.
            collector.attach_plan(tuple(step_versions[a]))
            fragment, _, _ = collector.sample_fragment(chosen, horizon)
            # Unused plan slots (fragment ended before the horizon) are rolled
            # back: only steps actually sampled keep a pinned version.
            del step_versions[a][collector.global_step:]
            assert len(step_versions[a]) == collector.global_step
            assert before + len(fragment.rows) == collector.global_step
            collector.on_boundary(fragment.rows[-1].terminated
                                  or fragment.rows[-1].truncated)
            round_fragments.append(fragment)
        round_fragments.sort(key=lambda f: f.identity)
        state, results = update(state, round_fragments)
        publisher.publish(state.policy)
        policies.append(state.policy)
        batches.append(tuple(f.identity for f in round_fragments))
        golden_fragments.append(tuple(round_fragments))
        golden_results.append(tuple(results))
        golden_states.append(state)
        golden_behavior.append(tuple(f.version for f in round_fragments))
        round_index += 1
    switch_plans = tuple(tuple(v) for v in step_versions)
    return ExternalPlan(
        seed=seed, actors=actors, episodes=episodes, horizon=horizon,
        switch_plans=switch_plans, batches=tuple(batches),
        policies=tuple(policies), golden_fragments=tuple(golden_fragments),
        golden_results=tuple(golden_results),
        golden_states=tuple(golden_states),
        golden_behavior=tuple(golden_behavior))
