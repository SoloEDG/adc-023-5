"""End-to-end takeover demonstration on the required configuration.

Runs seed 25 with four sampling actors, forty episodes each and a length cap
of 64, injecting fail-stop takeovers at the first step, mid-fragment and the
episode-end delivery boundary.  Prints the reconciliation verdicts, real
process pids, per-round publication status and the final parameter/momentum
match against the uninterrupted golden reference, plus startup/handoff timing.
"""
import json

from .plan import build_external_plan
from .coordinator import FaultSpec
from .scenario import run_takeover

_SEED = 25
_ACTORS = 4
_EPISODES = 40
_HORIZON = 64


def _mid_crash(plan, round_index, actor, fraction):
    fragment = next(f for f in plan.golden_fragments[round_index]
                    if f.actor == actor)
    length = len(fragment.rows)
    stop_after = max(1, min(length - 1, int(length * fraction)))
    return FaultSpec(round_index, actor, stop_after, mode='mid')


def main():
    plan = build_external_plan(seed=_SEED, actors=_ACTORS,
                               episodes=_EPISODES, horizon=_HORIZON)
    faults = [
        FaultSpec(round_index=1, actor=0, stop_after=1, mode='mid'),
        _mid_crash(plan, 3, 2, 0.4),
        FaultSpec(round_index=5, actor=1, stop_after=2, mode='late'),
    ]
    out = run_takeover(plan, faults=faults)
    gold = plan.golden_states[-1]
    theta_err = max(abs(a - b) for a, b in
                    zip(out['train_state'].policy.theta, gold.policy.theta))
    momentum_err = max(abs(a - b) for a, b in
                       zip(out['train_state'].momentum, gold.momentum))
    summary = {
        'config': {'seed': _SEED, 'actors': _ACTORS,
                   'episodes_per_actor': _EPISODES, 'horizon': _HORIZON},
        'initial_sampler_pids': list(out['initial_pids']),
        'final_sampler_pids': list(out['final_pids']),
        'takeover_events': out['events'],
        'rounds': out['reports'],
        'ledger': {
            'accepted_positions': len(out['ledger'].accepted_identities()),
            'duplicates_collapsed': len(out['ledger'].duplicates),
            'quarantined': len(out['ledger'].quarantined),
        },
        'all_rounds_published': all(r['published'] for r in out['reports']),
        'final_policy_version': out['train_state'].policy.version,
        'max_abs_theta_error': theta_err,
        'max_abs_momentum_error': momentum_err,
        'within_1e_10': max(theta_err, momentum_err) <= 1e-10,
    }
    print(json.dumps(summary, indent=2, default=_json_default))
    return summary


def _json_default(value):
    if isinstance(value, tuple):
        return list(value)
    return str(value)


if __name__ == '__main__':
    main()
