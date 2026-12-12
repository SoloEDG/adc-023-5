"""Recoverable sampling snapshots.

A recoverable state is captured at every confirmed delivery boundary and at
every in-flight step.  It carries everything required for a replacement
process to continue the *same* episode without replaying it from the start:

* environment state, clock and private environment RNG,
* the private action RNG (the action random stream),
* recurrent memory (hidden state) and the next observation,
* the cursor into the externally fixed policy switch plan,
* the in-flight fragment prefix, so its transition identities survive,
* the provenance chain recording which real process produced each step.

States are immutable values passed through shared memory; samplers can never
mutate learner state.  Digests cover canonical primitive content only, so two
independently produced but logically identical fragments hash identically.
"""
from dataclasses import dataclass
import hashlib
import pickle


def _canonical(value):
    """Reduce dataclasses/tuples/lists/bools to hashable primitive tuples."""
    if hasattr(value, '__dataclass_fields__'):
        return tuple((k, _canonical(getattr(value, k)))
                     for k in value.__dataclass_fields__)
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(v) for v in value)
    if isinstance(value, bool):
        return value
    return value


def digest_value(value):
    """Stable SHA-256 hex digest of canonical, pickle-independent content."""
    payload = pickle.dumps(_canonical(value), protocol=5)
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RecoverableState:
    # Actor / episode coordinates.
    actor: int
    episode: int
    position: int            # next step index inside the current episode
    global_step: int         # monotone actor step cursor == switch plan cursor
    hidden: float            # recurrent memory before the next observation
    observation: float       # next environment observation
    horizon: int
    # Environment internals.
    env_state: int
    env_clock: int
    env_rng: tuple           # random.Random.getstate()
    act_rng: tuple
    # In-flight fragment bookkeeping.
    frag_episode: int
    frag_start: int
    frag_version: int
    frag_hidden: float
    frag_rows: tuple         # Transition prefix already sampled this fragment
    frag_complete: bool
    # Last fully formed fragment and its content digest (None initially).
    last_identity: object
    last_digest: object
    # A fragment completed at a boundary but not yet delivery-acknowledged;
    # a replacement process re-emits this identical content rather than
    # resampling the position.  None when nothing is pending delivery.
    pending_fragment: object
    # Tuple of (producer_pid, global_step_from, global_step_to, inclusive).
    provenance: tuple

    def __post_init__(self):
        if self.actor < 0 or self.episode < 0 or self.position < 0 \
                or self.global_step < 0 or self.horizon < 1:
            raise ValueError('invalid recoverable state')
        if self.env_state not in (-1, 1) or self.env_clock < 0:
            raise ValueError('invalid environment snapshot')
        object.__setattr__(self, 'frag_rows', tuple(self.frag_rows))
        object.__setattr__(self, 'provenance', tuple(self.provenance))

    def content_digest(self):
        return digest_value(self)


def dumps(state):
    return pickle.dumps(state, protocol=5)


def loads(blob):
    return pickle.loads(blob)
