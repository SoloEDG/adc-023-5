"""One actor pins a policy for each fragment; episode memory survives cuts."""
import os
import random
from .environment import Process
from .fragments import Fragment, Transition
from .recovery import RecoverableState, digest_value

class Actor:
    def __init__(self, actor, seed=23):
        self.actor = actor
        self.env = Process(seed + actor)
        self.rng = random.Random(seed + 1000 + actor)
        self.observation = self.env.reset()
        self.hidden = 0.0
        self.episode = 0
        self.position = 0

    def sample(self, policy, length=8):
        if length < 1:
            raise ValueError('positive length required')
        start, initial, episode = self.position, self.hidden, self.episode
        rows = []
        for _ in range(length):
            h, p, _ = policy.forward(self.observation, self.hidden)
            action = int(self.rng.random() < p)
            _, logp, _ = policy.logp(self.observation, self.hidden, action)
            nxt, reward, terminal, truncated = self.env.step(action)
            # Auto-reset supplies the next actor input. The boundary row follows
            # the current collector convention, including its known limitation.
            delivered = self.env.reset() if terminal or truncated else nxt
            rows.append(Transition(self.observation, action, reward, delivered, terminal, truncated, logp))
            self.position += 1
            self.observation, self.hidden = delivered, h
            if terminal or truncated:
                self.episode += 1
                self.position, self.hidden = 0, 0.0
                break
        return Fragment(self.actor, episode, start, policy.version, initial, tuple(rows))


class RecoverableActor:
    """Step-level state machine whose snapshot resumes the same real episode.

    Sampling math mirrors ``Actor`` exactly; additionally every step can be
    snapshotted into a ``RecoverableState`` covering environment, both RNGs,
    recurrent memory, the policy-plan cursor and the in-flight prefix.  A
    replacement process restores from that state and only produces the
    undelivered suffix: existing prefix transitions keep their identities and
    are never resampled.
    """

    def __init__(self, actor, switch_plan, state=None, producer_pid=None,
                 horizon=64):
        self.actor = actor
        self.switch_plan = tuple(switch_plan)
        self.producer_pid = os.getpid() if producer_pid is None \
            else producer_pid
        if state is None:
            self.env = Process(25 + actor, horizon=horizon)
            self.rng = random.Random(25 + 1000 + actor)
            self.observation = self.env.reset()
            self.hidden = 0.0
            self.episode = 0
            self.position = 0
            self.global_step = 0
            self.frag_episode = 0
            self.frag_start = 0
            self.frag_version = self.switch_plan[0] if self.switch_plan \
                else -1
            self.frag_hidden = 0.0
            self.frag_rows = ()
            self.frag_complete = False
            self.last_identity = None
            self.last_digest = None
            self.pending_fragment = None
            self.provenance = ()
            self._step_from = 0
        else:
            self._restore(state)

    def _plan_version(self):
        gs = self.global_step
        if gs >= len(self.switch_plan):
            raise IndexError('policy switch plan exhausted')
        return int(self.switch_plan[gs])

    def attach_plan(self, switch_plan):
        """Bind/extend the frozen plan; re-pin the version of an empty open
        fragment from the current plan cursor."""
        self.switch_plan = tuple(switch_plan)
        if not self.frag_rows:
            self.frag_version = self._plan_version()

    def _restore(self, state):
        if state.actor != self.actor:
            raise ValueError('actor slot mismatch on restore')
        env = Process(0, horizon=state.horizon)
        env.state = state.env_state
        env.clock = state.env_clock
        env.rng = random.Random()
        env.rng.setstate(state.env_rng)
        self.env = env
        self.rng = random.Random()
        self.rng.setstate(state.act_rng)
        self.observation = state.observation
        self.hidden = state.hidden
        self.episode = state.episode
        self.position = state.position
        self.global_step = state.global_step
        self.frag_episode = state.frag_episode
        self.frag_start = state.frag_start
        self.frag_version = state.frag_version
        self.frag_hidden = state.frag_hidden
        self.frag_rows = state.frag_rows
        self.frag_complete = state.frag_complete
        self.last_identity = state.last_identity
        self.last_digest = state.last_digest
        self.pending_fragment = state.pending_fragment
        self.provenance = state.provenance
        self._step_from = state.global_step
        if state.frag_complete:
            # Boundary reached.  The completed fragment is either pending
            # delivery (re-emitted verbatim by the replacement) or, once
            # acknowledged, retired so the next sample opens a fresh fragment.
            if state.pending_fragment is None:
                self._open_next_fragment()
        # Otherwise the in-flight fragment (its identity, version, hidden
        # entry and prefix rows) is preserved verbatim for continuation.

    def _open_next_fragment(self):
        self.frag_episode = self.episode
        self.frag_start = self.position
        # The builder may not have extended the plan to this cursor yet.
        self.frag_version = self.switch_plan[self.global_step] \
            if self.global_step < len(self.switch_plan) else -1
        self.frag_hidden = self.hidden
        self.frag_rows = ()
        self.frag_complete = False
        self._step_from = self.global_step

    def snapshot(self):
        return RecoverableState(
            actor=self.actor, episode=self.episode, position=self.position,
            global_step=self.global_step, hidden=self.hidden,
            observation=self.observation, horizon=self.env.horizon,
            env_state=self.env.state, env_clock=self.env.clock,
            env_rng=self.env.rng.getstate(), act_rng=self.rng.getstate(),
            frag_episode=self.frag_episode, frag_start=self.frag_start,
            frag_version=self.frag_version, frag_hidden=self.frag_hidden,
            frag_rows=self.frag_rows, frag_complete=self.frag_complete,
            last_identity=self.last_identity, last_digest=self.last_digest,
            pending_fragment=self.pending_fragment,
            provenance=self.provenance)

    def step_once(self, policy):
        """Sample one transition under the fragment's pinned behavior version.

        A fragment pins its behavior version for its whole life.  When a
        replacement process resumes an *in-flight* fragment, the plan cursor
        may already point at a later published version, but the surviving
        fragment must keep the version it started with; only a freshly opened
        fragment is cross-checked against the current plan cursor.
        """
        if self.frag_rows:
            # Continuation of an existing fragment: the pinned version wins.
            version = self.frag_version
        else:
            version = self._plan_version()
            if version != self.frag_version:
                raise ValueError('policy switched inside an open fragment')
        if policy.version != version:
            raise ValueError('received policy does not match switch plan')
        h, p, _ = policy.forward(self.observation, self.hidden)
        action = int(self.rng.random() < p)
        _, logp, _ = policy.logp(self.observation, self.hidden, action)
        nxt, reward, terminal, truncated = self.env.step(action)
        delivered = self.env.reset() if terminal or truncated else nxt
        row = Transition(self.observation, action, reward, delivered,
                         terminal, truncated, logp)
        self.frag_rows = self.frag_rows + (row,)
        self.position += 1
        self.global_step += 1
        self.observation, self.hidden = delivered, h
        return row, (terminal or truncated)

    def complete_fragment(self):
        fragment = Fragment(self.actor, self.frag_episode, self.frag_start,
                            self.frag_version, self.frag_hidden,
                            self.frag_rows)
        identity = fragment.identity
        if self.last_identity is not None and identity <= self.last_identity:
            raise ValueError('fragment identity regression')
        self.last_identity = identity
        self.last_digest = digest_value(fragment)
        self.frag_complete = True
        # Hold the completed fragment as pending delivery until the
        # coordinator acknowledges it; the boundary snapshot retains it.
        self.pending_fragment = fragment
        return fragment

    def has_pending(self):
        return self.pending_fragment is not None

    def claim_pending(self):
        """Re-emit an identical, already completed fragment without sampling."""
        if self.pending_fragment is None:
            raise ValueError('no pending fragment to claim')
        return self.pending_fragment

    def acknowledge(self, identity):
        """Retire a confirmed fragment and open the next one.

        Idempotent: acknowledging an already-retired identity is a no-op,
        because the single-content ledger may legitimately trigger more than
        one reconciliation path (late message and replacement re-emission)
        for the same position.
        """
        if self.pending_fragment is None:
            return False
        if self.pending_fragment.identity != identity:
            raise ValueError('acknowledgement does not match pending content')
        terminal = self.pending_fragment.rows[-1].terminated \
            or self.pending_fragment.rows[-1].truncated
        self.pending_fragment = None
        if terminal:
            self.episode += 1
            self.position, self.hidden = 0, 0.0
        self.provenance = self.provenance + ((
            self.producer_pid, self._step_from, self.global_step),)
        self._open_next_fragment()
        return True

    def on_boundary(self, terminal):
        # Retained for the golden builder, which never crashes and confirms
        # each fragment immediately.
        if self.pending_fragment is not None:
            self.acknowledge(self.pending_fragment.identity)
        elif terminal:
            self.episode += 1
            self.position, self.hidden = 0, 0.0
            self.provenance = self.provenance + ((
                self.producer_pid, self._step_from, self.global_step),)
            self._open_next_fragment()

    def sample_fragment(self, policy, max_steps, stop_after=None):
        """Drive up to ``max_steps`` transitions.

        ``stop_after`` (1-indexed within this call) simulates a crash: no
        fragment is returned; only step-level checkpoints already written can
        recover the work.
        """
        crashed = stop_after is not None
        steps = 0
        terminal = False
        while steps < max_steps:
            row, terminal = self.step_once(policy)
            steps += 1
            if crashed and steps == stop_after:
                return None, steps, True
            if terminal:
                break
        return self.complete_fragment(), steps, False

    def remaining_episodes(self, target_episodes):
        return max(0, target_episodes - self.episode)
