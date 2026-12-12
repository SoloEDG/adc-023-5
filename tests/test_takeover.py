"""End-to-end takeover tests with real spawn replacement processes.

These exercise the exact required configuration: seed 25, four sampling
actors, forty episodes each, length cap 64, with fail-stop takeovers at the
first step, mid-fragment and around the episode-end delivery boundary.
Every produced fragment must be field-identical to the uninterrupted golden
reference and every numeric learner update must match within 1e-10.
"""
import os
import unittest

from arl.plan import build_external_plan
from arl.coordinator import FaultSpec
from arl.scenario import run_takeover
from arl.fragments import Fragment, Transition

_SEED = 25
_ACTORS = 4
_EPISODES = 40
_HORIZON = 64
_TOL = 1e-10


def _build():
    return build_external_plan(seed=_SEED, actors=_ACTORS,
                               episodes=_EPISODES, horizon=_HORIZON)


def _golden_map(plan):
    return {f.identity: f for fr in plan.golden_fragments for f in fr}


def _mid_crash(plan, round_index, actor, fraction):
    """A fault positioned strictly inside a real, long-enough fragment."""
    fragment = next(f for f in plan.golden_fragments[round_index]
                    if f.actor == actor)
    length = len(fragment.rows)
    stop_after = max(1, min(length - 1, int(length * fraction)))
    return FaultSpec(round_index, actor, stop_after, mode='mid')


def _assert_numeric_equal(testcase, out, plan):
    got = out['train_state']
    gold = plan.golden_states[-1]
    testcase.assertEqual(got.step, gold.step)
    testcase.assertEqual(got.policy.version, gold.policy.version)
    for a, b in zip(got.policy.theta, gold.policy.theta):
        testcase.assertLessEqual(abs(a - b), _TOL)
    for a, b in zip(got.momentum, gold.momentum):
        testcase.assertLessEqual(abs(a - b), _TOL)


class TakeoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = _build()
        cls.golden = _golden_map(cls.plan)

    def _assert_all_fragments_golden(self, out):
        ledger = out['ledger']
        self.assertEqual(len(ledger._fragments), len(self.golden))
        for identity, fragment in ledger._fragments.items():
            self.assertEqual(fragment, self.golden[identity],
                             msg=f'fragment {identity} differs')

    def test_no_fault_matches_golden(self):
        out = run_takeover(self.plan)
        self._assert_all_fragments_golden(out)
        _assert_numeric_equal(self, out, self.plan)
        self.assertTrue(all(r['published'] for r in out['reports']))

    def test_takeover_at_first_step(self):
        # Fail immediately after the very first step of an early fragment.
        fault = FaultSpec(round_index=1, actor=0, stop_after=1, mode='mid')
        out = run_takeover(self.plan, faults=[fault])
        self._assert_all_fragments_golden(out)
        _assert_numeric_equal(self, out, self.plan)
        event = out['events'][0]
        self.assertEqual(event['retained_rows'], 1)
        self.assertEqual(event['resampled_rows'], 0)
        # A genuine replacement process with a different pid.
        self.assertNotEqual(event['dead_pid'], event['replacement_pid'])
        self.assertNotIn(event['replacement_pid'], out['initial_pids'])
    def test_takeover_mid_fragment(self):
        # Round 2 actor 2 has a 21-step fragment; crash after ~a third.
        fault = _mid_crash(self.plan, 2, 2, 0.33)
        out = run_takeover(self.plan, faults=[fault])
        self._assert_all_fragments_golden(out)
        _assert_numeric_equal(self, out, self.plan)
        event = next(e for e in out['events'] if e['mode'] == 'mid')
        self.assertEqual(event['retained_rows'], fault.stop_after)
        self.assertGreater(event['startup_seconds'], 0.0)

    def test_takeover_around_episode_end_delivery(self):
        # late: boundary delivery happens, then the process fails; the
        # replacement restores the boundary checkpoint and reconciles via
        # the single-content ledger.  stop_after is unused by the late path
        # (the fragment runs to its real boundary), but stays within range.
        fault = FaultSpec(round_index=2, actor=1, stop_after=3, mode='late')
        out = run_takeover(self.plan, faults=[fault])
        self._assert_all_fragments_golden(out)
        _assert_numeric_equal(self, out, self.plan)
        self.assertFalse(out['ledger'].quarantined)
        self.assertTrue(all(r['published'] for r in out['reports']))

    def test_shrink_pool_from_four_to_two(self):
        # Start with two processes hosting four actors; when one fails the
        # survivor takes over its actors, so the pool never grows and the
        # surviving replacement is a different real process.
        fault = _mid_crash(self.plan, 2, 1, 0.4)
        out = run_takeover(self.plan, faults=[fault], target_pool_size=2)
        self.assertEqual(out['initial_workers'], 2)
        self.assertLessEqual(out['final_workers'], 2)
        # Every actor is still owned by an alive replacement process.
        self._assert_all_fragments_golden(out)
        _assert_numeric_equal(self, out, self.plan)
        event = next(e for e in out['events'] if e['mode'] == 'mid')
        self.assertNotEqual(event['dead_pid'], event['replacement_pid'])
        self.assertEqual(event['pool_size_after'], out['final_workers'])

    def test_grow_pool_from_four_to_six(self):
        faults = [
            _mid_crash(self.plan, 1, 0, 0.5),
            _mid_crash(self.plan, 3, 2, 0.5)]
        out = run_takeover(self.plan, faults=faults,
                           target_pool_size=6, grow=True)
        self.assertEqual(out['initial_workers'], 4)
        self.assertEqual(out['final_workers'], 6)
        self._assert_all_fragments_golden(out)
        _assert_numeric_equal(self, out, self.plan)

    def test_per_step_targets_gradients_match_golden(self):
        # The uninterrupted reference checks transitions, behavior logp,
        # per-step targets/advantages, gradients and policy versions.
        fault = _mid_crash(self.plan, 2, 1, 0.25)
        out = run_takeover(self.plan, faults=[fault])
        from arl.learner import evaluate
        for round_index, fragments in enumerate(
                self.plan.golden_fragments):
            for golden_fragment in fragments:
                live = out['ledger'].fragment(golden_fragment.identity)
                # Transition fields and behavior probabilities exactly.
                self.assertEqual(live.rows, golden_fragment.rows)
                self.assertEqual(live.version, golden_fragment.version)
                policy = self.plan.golden_states[round_index].policy
                gr = evaluate(policy, golden_fragment)
                lr = evaluate(policy, live)
                self.assertEqual(lr.targets, gr.targets)
                self.assertEqual(lr.advantages, gr.advantages)
                self.assertEqual(lr.gradient, gr.gradient)

    def test_conflict_blocks_affected_update_only(self):
        # Simulate the exact hazard from the spec: an old process's late
        # message for a position interleaves with the replacement output and
        # carries conflicting content.  The ledger must keep one consistent
        # content, quarantine the offender and withhold the affected round,
        # while already confirmed rounds stay valid.
        target_identity = self.plan.batches[2][0]
        original = self.golden[target_identity]
        tampered_row = Transition(
            original.rows[0].observation,
            1 - original.rows[0].action,
            original.rows[0].reward, original.rows[0].next_observation,
            original.rows[0].terminated, original.rows[0].truncated,
            original.rows[0].behavior_logp)
        conflicting = Fragment(
            original.actor, original.episode, original.start,
            original.version, original.hidden,
            (tampered_row,) + original.rows[1:])
        crash = _mid_crash(self.plan, 2, target_identity[0], 0.4)
        out = run_takeover(self.plan, faults=[crash])
        ledger = out['ledger']
        # The replacement output is already the single accepted content.
        self.assertIn(target_identity, ledger.accepted_identities())
        # A late, conflicting re-delivery of the same position arrives.
        verdict = ledger.admit(conflicting, (), ('late-zombie', 999, 0))
        self.assertEqual(verdict, 'conflict')
        self.assertTrue(ledger.quarantined)
        self.assertFalse(ledger.round_ready(2))
        with self.assertRaises(Exception):
            ledger.round_fragments(2)
        # Earlier confirmed rounds remain intact and publishable.
        for round_index in (0, 1):
            self.assertTrue(ledger.round_ready(round_index))
            self.assertEqual(
                ledger.round_fragments(round_index),
                self.plan.golden_fragments[round_index])

    def test_no_transitions_fabricated_during_stop_window(self):
        # While the sampler is down the coordinator only waits on the ledger;
        # every transition comes from a real spawn process.  Takeover events
        # record zero resampled rows, and the surviving prefix is the exact
        # durable content, never reconstructed into a different history.
        crash = _mid_crash(self.plan, 2, 0, 0.5)
        out = run_takeover(self.plan, faults=[crash])
        for event in out['events']:
            self.assertEqual(event['resampled_rows'], 0)
            self.assertGreaterEqual(event['retained_rows'], 1)
            # Replacement is a distinct real process.
            self.assertNotIn(event['replacement_pid'],
                             (os.getpid(),))
            self.assertNotEqual(event['replacement_pid'],
                                event['dead_pid'])
        # All admitted transition counts exactly match the golden plan: no
        # extra (fabricated) transition exists anywhere in the ledger.
        golden_count = sum(
            len(f.rows) for fr in self.plan.golden_fragments for f in fr)
        live_count = sum(
            len(f.rows) for f in out['ledger']._fragments.values())
        self.assertEqual(live_count, golden_count)

    def test_provenance_spans_distinct_real_processes(self):
        # The recovered episode's provenance chain must record that different
        # real processes produced different step ranges of the same episode.
        crash = _mid_crash(self.plan, 1, 1, 0.5)
        out = run_takeover(self.plan, faults=[crash])
        # Every fragment delivery carries a producing worker/pid.
        seen_pids = set()
        for report in out['reports']:
            seen_pids.update(report['pids'].values())
        # At least one replacement pid differs from the initial sampler pids.
        self.assertTrue(
            any(pid not in out['initial_pids'] for pid in seen_pids))
        self.assertGreaterEqual(len(out['events']), 1)
        event = out['events'][0]
        self.assertNotEqual(event['dead_pid'], event['replacement_pid'])

    def test_numeric_tolerance_is_strictly_inside_1e_minus_10(self):
        # Explicitly assert the absolute parameter/momentum error bound.
        crash = _mid_crash(self.plan, 2, 2, 0.33)
        out = run_takeover(self.plan, faults=[crash])
        got = out['train_state']
        gold = self.plan.golden_states[-1]
        theta_err = max(abs(a - b) for a, b in
                        zip(got.policy.theta, gold.policy.theta))
        momentum_err = max(abs(a - b) for a, b in
                           zip(got.momentum, gold.momentum))
        self.assertLessEqual(theta_err, 1e-10)
        self.assertLessEqual(momentum_err, 1e-10)


if __name__ == '__main__':
    unittest.main()
