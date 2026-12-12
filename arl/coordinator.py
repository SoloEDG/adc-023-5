"""Coordinator: dynamic sampler pool, takeovers and a single-content ledger.

The coordinator never samples transitions itself.  While a sampler is down it
blocks on the ledger; new transitions only appear after a real replacement
process has been spawned and has restored the durable checkpoint.

One sampling position (fragment identity) admits exactly one consistent
content into training:

* identical re-deliveries (a late message from a dead process and the
  replacement output, for instance) collapse to one ledger entry by digest;
* conflicting content for the same identity is quarantined and the affected
  learner round is *not* published;
* fragments already confirmed from completed rounds stay valid forever.
"""
from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import queue
import time

from .checkpoint import CheckpointStore
from .worker import sampler_worker
from .recovery import digest_value


class LedgerConflict(RuntimeError):
    pass


class FragmentLedger:
    """Identity-keyed content authority with round-level publish gating."""

    def __init__(self):
        self._digests = {}
        self._fragments = {}
        self._provenance = {}
        self._sources = {}
        self.duplicates = []
        self.quarantined = []
        self.conflicted_rounds = set()
        self._round_identities = {}

    def register_round(self, round_index, identities):
        self._round_identities[round_index] = tuple(identities)

    def admit(self, fragment, provenance, source):
        identity = fragment.identity
        digest = digest_value(fragment)
        known = self._digests.get(identity)
        if known is None:
            self._digests[identity] = digest
            self._fragments[identity] = fragment
            self._provenance[identity] = tuple(provenance)
            self._sources[identity] = source
            return 'accepted'
        if digest == known:
            self.duplicates.append(
                (identity, self._sources[identity], source))
            return 'duplicate'
        self.quarantined.append(
            (identity, self._fragments[identity], fragment))
        for round_index, ids in self._round_identities.items():
            if identity in ids:
                self.conflicted_rounds.add(round_index)
        return 'conflict'

    def fragment(self, identity):
        return self._fragments.get(identity)

    def provenance(self, identity):
        return self._provenance.get(identity)

    def round_ready(self, round_index):
        if round_index in self.conflicted_rounds:
            return False
        return all(i in self._digests
                   for i in self._round_identities[round_index])

    def round_fragments(self, round_index):
        if not self.round_ready(round_index):
            raise LedgerConflict('round blocked by content conflict')
        return tuple(self._fragments[i]
                     for i in self._round_identities[round_index])

    def accepted_identities(self):
        return frozenset(self._digests)


@dataclass(frozen=True)
class FaultSpec:
    """Fail the sampler hosting ``actor`` during ``round_index``.

    * ``mid``  -- hard fail after ``stop_after`` steps, no fragment delivered;
    * ``late`` -- deliver the boundary fragment, then hard fail before the
                  next command (late message vs. replacement interleaving);
    * ``orphan`` -- no direct fault; the actor's host died because a co-located
                  actor triggered the fail-stop.
    """
    round_index: int
    actor: int
    stop_after: int
    mode: str = 'mid'


@dataclass
class TakeoverEvent:
    round_index: int
    actor: int
    dead_worker: int
    replacement_worker: int
    dead_pid: int
    replacement_pid: int
    checkpoint_seq: int
    restored_global_step: int
    retained_rows: int
    resampled_rows: int
    mode: str
    pool_size_after: int
    startup_seconds: float
    handoff_seconds: float


class SamplingPool:
    """Dynamic pool of real spawn workers backed by checkpoint slots."""

    def __init__(self, actors, plan, horizon, capacity=1 << 18,
                 queue_capacity=256, poll_timeout=20.0):
        self.actors = actors
        self.plan = plan
        self.horizon = horizon
        self.ctx = mp.get_context('spawn')
        self.store = CheckpointStore(actors, capacity=capacity, ctx=self.ctx)
        self.queue_capacity = queue_capacity
        self.poll_timeout = poll_timeout
        # A single bounded shared output queue.  Workers must never close it:
        # the queue's pipe/semaphores are reference-counted by the resource
        # tracker, so an individual writer's clean exit does not tear the
        # queue down while the coordinator and surviving workers still hold
        # references.  This allows an efficient single blocking read instead
        # of polling one queue per worker.
        self.output = self.ctx.Queue(maxsize=queue_capacity)
        self.workers = {}
        self.cmd_queues = {}
        self.worker_pids = {}
        self.actor_owner = {}
        self.next_worker_id = 0
        self.events = []
        self.closed = False
        self._stash = deque()
        self._dead_workers = set()

    # --------------------------------------------------------------- #
    def _get_message(self, predicate, watch=None, timeout=None):
        deadline = time.monotonic() + (timeout or self.poll_timeout)
        while time.monotonic() < deadline:
            # First consume anything previously stashed for other requests.
            for index in range(len(self._stash)):
                message = self._stash[index]
                if predicate(message):
                    del self._stash[index]
                    return message
            try:
                wait = min(0.1, max(0.005,
                                    deadline - time.monotonic()))
                message = self.output.get(timeout=wait)
            except queue.Empty:
                self._raise_if_worker_died(only=watch)
                continue
            if message[0] == 'error':
                raise RuntimeError(f'sampler error: {message[3]}')
            if predicate(message):
                return message
            self._stash.append(message)
        cmd_sizes = {w: q.qsize() for w, q in self.cmd_queues.items()}
        raise TimeoutError(
            f'worker message timeout (watch={watch}, '
            f'stashed={len(self._stash)}, '
            f'dead={sorted(self._dead_workers)}, '
            f'alive={self.alive_workers()}, '
            f'output_qsize={self.output.qsize()}, '
            f'cmd_qsizes={cmd_sizes})')

    def _raise_if_worker_died(self, only=None):
        for worker_id, process in list(self.workers.items()):
            if only is not None and worker_id != only:
                continue
            if worker_id in self._dead_workers:
                continue
            if not process.is_alive() and process.exitcode not in (None, 0):
                raise ProcessLookupError(worker_id)

    # --------------------------------------------------------------- #
    def start_worker(self, actor_assignments):
        """Spawn a real process and attach (actor, restore-state) pairs."""
        t0 = time.perf_counter()
        worker_id = self.next_worker_id
        self.next_worker_id += 1
        commands = self.ctx.Queue(maxsize=self.queue_capacity)
        process = self.ctx.Process(
            target=sampler_worker,
            args=(worker_id, self.store.names, self.store.locks,
                  self.store.capacity, commands, self.output))
        process.start()
        self.cmd_queues[worker_id] = commands
        self.workers[worker_id] = process
        # Process spawn plus module import needs a more generous budget than
        # steady-state message handoff, especially under test parallelism.
        ready = self._get_message(
            lambda m: m[0] == 'ready' and m[2] == worker_id,
            watch=worker_id, timeout=45.0)
        self.worker_pids[worker_id] = ready[1]
        startup = time.perf_counter() - t0
        for actor, state in actor_assignments:
            commands.put(('init', actor, self.plan.switch_plans[actor],
                          state, self.horizon))
            self._get_message(
                lambda m, w=worker_id, a=actor:
                m[0] == 'inited' and m[2] == w and m[3] == a,
                watch=worker_id, timeout=30.0)
            self.actor_owner[actor] = worker_id
        return worker_id, startup

    def claim_pending(self, actor):
        """Ask the owner to re-emit a restored pending fragment, if any."""
        worker_id = self.actor_owner[actor]
        self.cmd_queues[worker_id].put(('claim', actor))
        message = self._get_message(
            lambda m, a=actor:
            (m[0] == 'fragment' or m[0] == 'empty') and m[3] == a,
            watch=worker_id)
        return None if message[0] == 'empty' else message

    def initial_pool(self, assignments_by_worker):
        for assignment in assignments_by_worker:
            self.start_worker([(a, None) for a in assignment])

    def request_sample(self, actor, policy, fault=None):
        worker_id = self.actor_owner[actor]
        stop_after = fault.stop_after if fault is not None else None
        crash_kind = 'late_hard' if fault is not None \
            and fault.mode == 'late' else ('hard' if fault else None)
        self.cmd_queues[worker_id].put(
            ('sample', actor, policy, self.horizon, stop_after, crash_kind))

    def acknowledge(self, actor, identity):
        """Confirm a delivered fragment so its pending copy is retired.

        A dead owner cannot be acknowledged: its in-memory pending copy dies
        with the process, while the durable content has already been accepted
        by the ledger.  Only the current live owner needs the ack; if that
        owner dies before the ack lands, treat the durable content as the
        source of truth and skip retirement rather than failing the round.
        """
        worker_id = self.actor_owner[actor]
        if worker_id in self._dead_workers \
                or not self.workers[worker_id].is_alive():
            return False
        self.cmd_queues[worker_id].put(('ack', actor, identity))
        try:
            self._get_message(
                lambda m, w=worker_id, a=actor:
                m[0] == 'acked' and m[2] == w and m[3] == a,
                watch=worker_id)
        except ProcessLookupError:
            self._dead_workers.add(worker_id)
            return False
        return True

    def get_fragment(self, actor):
        message = self._get_message(
            lambda m, a=actor: m[0] == 'fragment' and m[3] == a)
        _, pid, worker_id, actor_id, fragment, provenance, seq = message
        return {'pid': pid, 'worker_id': worker_id, 'actor': actor_id,
                'fragment': fragment, 'provenance': provenance, 'seq': seq}

    # --------------------------------------------------------------- #
    def is_dead(self, worker_id):
        process = self.workers[worker_id]
        return (not process.is_alive()) and process.exitcode not in (None, 0)

    def takeover(self, fault, replacement_worker_id=None):
        """Worker-level failover in a real replacement process.

        Every actor that was co-located on the dead worker is migrated
        together from its own durable checkpoint.  ``replacement_worker_id``
        names a surviving resident (shrink); ``None`` spawns one dedicated
        replacement process (growth).
        """
        t0 = time.perf_counter()
        actor = fault.actor
        dead_worker = self.actor_owner[actor]
        dead_pid = self.worker_pids[dead_worker]
        process = self.workers[dead_worker]
        if process.is_alive():
            # Normally the fail-stop process has already exited; only wait
            # (then terminate) if it is somehow still running.
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        else:
            process.join(timeout=0.1)
        self._dead_workers.add(dead_worker)
        # All actors hosted by the now-dead worker become migrants.
        migrants = sorted(a for a, owner in self.actor_owner.items()
                          if owner == dead_worker)
        # Drain any late in-flight messages from the shared output queue,
        # keeping the dead worker's fragments and stashing the rest.
        late_by_actor = {}
        while True:
            try:
                message = self.output.get_nowait()
            except queue.Empty:
                break
            if message[0] == 'fragment' and message[3] in migrants:
                late_by_actor[message[3]] = message
            else:
                self._stash.append(message)
        restored = []
        for migrant in migrants:
            seq, _hex, state = self.store.read(migrant)
            restored.append((migrant, seq, state))
        one_per_actor = (replacement_worker_id is None
                         and getattr(self, '_grow', False))
        if replacement_worker_id is not None:
            startup = 0.0
            replacement_id = replacement_worker_id
            commands = self.cmd_queues[replacement_id]
            for migrant, _seq, state in restored:
                commands.put(('init', migrant,
                              self.plan.switch_plans[migrant], state,
                              self.horizon))
                self._get_message(
                    lambda m, w=replacement_id, a=migrant:
                    m[0] == 'inited' and m[2] == w and m[3] == a,
                    watch=replacement_id, timeout=30.0)
                self.actor_owner[migrant] = replacement_id
            placement = {a: replacement_id for a, _s, _st in restored}
        elif one_per_actor:
            # Growth: every migrated actor gets its own dedicated replacement
            # process, so worker count can exceed the number of actors.
            placement = {}
            startup = 0.0
            for migrant, _seq, state in restored:
                wid, started = self.start_worker([(migrant, state)])
                placement[migrant] = wid
                startup = max(startup, started)
        else:
            replacement_id, startup = self.start_worker(
                [(a, st) for a, _s, st in restored])
            placement = {a: replacement_id for a, _s, _st in restored}
        handoff = time.perf_counter() - t0
        events = []
        for migrant, seq, state in restored:
            wid = placement[migrant]
            events.append(TakeoverEvent(
                round_index=fault.round_index, actor=migrant,
                dead_worker=dead_worker, replacement_worker=wid,
                dead_pid=dead_pid,
                replacement_pid=self.worker_pids[wid],
                checkpoint_seq=seq, restored_global_step=state.global_step,
                retained_rows=len(state.frag_rows), resampled_rows=0,
                mode=(fault.mode if migrant == actor else 'orphan'),
                pool_size_after=self.alive_count(),
                startup_seconds=startup, handoff_seconds=handoff))
        self.events.extend(events)
        primary = next(e for e in events if e.actor == actor)
        primary_state = next(st for a, _s, st in restored if a == actor)
        return primary, primary_state, late_by_actor.get(actor), \
            late_by_actor, events

    def spawn_standby(self):
        """Spawn a real idle resident process holding no actors."""
        wid, started = self.start_worker([])
        return wid, started

    def reach_width(self, target):
        """Add real idle processes until the alive pool reaches ``target``."""
        added = []
        while self.alive_count() < target:
            wid, _started = self.spawn_standby()
            added.append(wid)
        return added

    def alive_count(self):
        return sum(1 for wid, p in self.workers.items()
                   if wid not in self._dead_workers and p.is_alive())

    def alive_workers(self):
        return [w for w, p in self.workers.items()
                if w not in self._dead_workers and p.is_alive()]

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        for commands in self.cmd_queues.values():
            try:
                commands.put(('shutdown',), timeout=1)
            except (queue.Full, BrokenPipeError, OSError):
                pass
        deadline = time.monotonic() + 3
        for process in self.workers.values():
            process.join(timeout=max(0.0, deadline - time.monotonic()))
        for process in self.workers.values():
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
        self.output.close()
        self.output.cancel_join_thread()
        for commands in self.cmd_queues.values():
            commands.close()
            commands.cancel_join_thread()
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()
