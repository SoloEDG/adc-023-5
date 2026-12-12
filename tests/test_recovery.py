"""Unit tests for recoverable state, checkpoints and the content ledger."""
import math
import unittest

from arl.fragments import Fragment, Transition
from arl.model import Policy
from arl.sampling import Actor, RecoverableActor
from arl.recovery import RecoverableState, digest_value
from arl.coordinator import FragmentLedger, LedgerConflict
from arl.checkpoint import CheckpointStore


def _plan(version=0, steps=128):
    return (version,) * steps


class RecoverableStateTests(unittest.TestCase):
    def test_snapshot_resume_matches_uninterrupted(self):
        # Interrupt mid-fragment (never reaching a boundary), restore from the
        # durable snapshot in a fresh actor, and continue the SAME fragment;
        # the stitched rows equal one uninterrupted fragment.
        policy = Policy()
        whole, _, _ = RecoverableActor(0, _plan()).sample_fragment(policy, 12)

        actor = RecoverableActor(0, _plan())
        for _ in range(5):
            actor.step_once(policy)
        prefix_rows = actor.frag_rows
        # Crash before the boundary: the in-flight state is the checkpoint.
        state = actor.snapshot()
        replacement = RecoverableActor(0, _plan(), state=state)
        # The restored actor keeps the 5-row prefix and adds only 7 steps;
        # the completed fragment holds the full 12 transitions.
        suffix, steps, _ = replacement.sample_fragment(policy, 7)
        self.assertEqual(steps, 7)
        self.assertEqual(len(suffix.rows), 12)
        self.assertEqual(suffix.rows[:5], prefix_rows)
        self.assertEqual(suffix.rows, whole.rows)
        # The replacement fragment keeps the original identity and version.
        self.assertEqual(suffix.identity, whole.identity)
        self.assertEqual(suffix.version, whole.version)
        self.assertEqual(suffix.hidden, whole.hidden)

    def test_restore_preserves_rng_hidden_and_prefix(self):
        policy = Policy()
        actor = RecoverableActor(1, _plan())
        # Mid-fragment state: five steps snapshotted before any boundary.
        for _ in range(5):
            actor.step_once(policy)
        state = actor.snapshot()
        self.assertEqual(len(state.frag_rows), 5)
        self.assertFalse(state.frag_complete)
        revived = RecoverableActor(1, _plan(), state=state)
        # Same fragment identity/version/hidden entry, prefix untouched.
        self.assertEqual(revived.frag_episode, state.frag_episode)
        self.assertEqual(revived.frag_start, state.frag_start)
        self.assertEqual(revived.frag_version, state.frag_version)
        self.assertEqual(revived.frag_rows, state.frag_rows)
        # Restored actor retains the prefix and appends only 7 new steps.
        rest, steps, _ = revived.sample_fragment(policy, 7)
        self.assertEqual(steps, 7)
        self.assertEqual(rest.rows[:5], state.frag_rows)
        full, _, _ = RecoverableActor(1, _plan()).sample_fragment(policy, 12)
        self.assertEqual(rest.rows, full.rows)

    def test_matches_original_actor_math(self):
        # Same seeds/horizon: RecoverableActor is bit-identical to baseline.
        policy = Policy()
        a = Actor(2, seed=25)
        r = RecoverableActor(2, _plan(), horizon=13)
        fa = a.sample(policy, 13)
        fr, _, _ = r.sample_fragment(policy, 13)
        self.assertEqual(fr, fa)


class CheckpointTests(unittest.TestCase):
    def test_roundtrip_and_digest(self):
        store = CheckpointStore(2, capacity=1 << 16)
        try:
            actor = RecoverableActor(0, _plan())
            policy = Policy()
            actor.sample_fragment(policy, 4)
            seq = store.write(0, actor.snapshot())
            read_seq, _hex, state = store.read(0)
            self.assertEqual(seq, read_seq)
            self.assertEqual(state, actor.snapshot())
            self.assertIsNone(store.read(1))
        finally:
            store.close()

    def test_payload_corruption_detected(self):
        store = CheckpointStore(2, capacity=1 << 16)
        try:
            actor = RecoverableActor(0, _plan())
            store.write(0, actor.snapshot())
            # Tamper with a payload byte behind the integrity header.
            shm = store._shm[0]
            shm.buf[40] = (shm.buf[40] ^ 0xFF) & 0xFF
            with self.assertRaises(RuntimeError):
                store.read(0)
        finally:
            store.close()


class LedgerTests(unittest.TestCase):
    def _fragment(self, identity, action=1):
        actor, episode, start = identity
        row = Transition(1, action, 1.0, 1, False, False, -0.5)
        return Fragment(actor, episode, start, 0, 0.0, (row, row))

    def test_duplicate_collapses_to_single_content(self):
        ledger = FragmentLedger()
        identity = (0, 0, 0)
        f1 = self._fragment(identity)
        f2 = self._fragment(identity)   # logically identical, separate object
        ledger.register_round(0, [identity])
        self.assertEqual(ledger.admit(f1, (), ('late', 1, 0)), 'accepted')
        self.assertEqual(ledger.admit(f2, (), ('replacement', 2, 1)),
                         'duplicate')
        self.assertTrue(ledger.round_ready(0))
        self.assertEqual(ledger.round_fragments(0), (f1,))

    def test_conflict_quarantines_and_blocks_round(self):
        ledger = FragmentLedger()
        identity = (0, 0, 0)
        other = (1, 0, 0)
        ledger.register_round(0, [identity, other])
        good = self._fragment(identity, action=1)
        bad = self._fragment(identity, action=0)
        ledger.admit(good, (), ('late', 1, 0))
        verdict = ledger.admit(bad, (), ('replacement', 2, 1))
        self.assertEqual(verdict, 'conflict')
        self.assertEqual(len(ledger.quarantined), 1)
        ledger.admit(self._fragment(other), (), ('fresh', 3, 0))
        self.assertFalse(ledger.round_ready(0))
        with self.assertRaises(LedgerConflict):
            ledger.round_fragments(0)

    def test_confirmed_earlier_round_stays_valid(self):
        ledger = FragmentLedger()
        id0, id1 = (0, 0, 0), (0, 1, 0)
        ledger.register_round(0, [id0])
        ledger.admit(self._fragment(id0), (), ('fresh', 1, 0))
        self.assertTrue(ledger.round_ready(0))
        kept = ledger.round_fragments(0)
        # A later conflict must not invalidate the confirmed round.
        ledger.register_round(1, [id1])
        ledger.admit(self._fragment(id1, 1), (), ('fresh', 1, 1))
        ledger.admit(self._fragment(id1, 0), (), ('fresh', 2, 1))
        self.assertFalse(ledger.round_ready(1))
        self.assertEqual(ledger.round_fragments(0), kept)


if __name__ == '__main__':
    unittest.main()
