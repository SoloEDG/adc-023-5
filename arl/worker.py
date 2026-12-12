"""Real spawn sampler workers with step-level checkpoints and fault injection.

A worker may host several actors (so the pool can shrink from 4 to 2) and may
receive actors revived from checkpoints (so it can grow from 4 to 6).  All
targets are module-level functions, as required by the spawn start method.

Checkpoint discipline inside a worker:

* after every environment step the full recoverable state is written to the
  actor's shared-memory slot *before* anything else happens;
* at a boundary the completed fragment stays *pending delivery* inside the
  durable snapshot until the coordinator acknowledges it, so a replacement
  process can re-emit the identical content instead of resampling it;
* crash injection happens only after the relevant checkpoint writes, so the
  replacement process never has to fabricate a missing transition.

Fail-stop emulation raises :class:`InjectedCrash` and terminates the process
with a non-zero exit code through normal interpreter shutdown rather than
``os._exit``.  Abrupt ``os._exit`` can leave the shared output queue's
cross-process write semaphore permanently held, which would block every
surviving worker; clean shutdown joins the queue feeder thread and releases
that lock while still presenting a dead (non-zero exit) process to the
coordinator.
"""
import os
import queue
import sys
import traceback

from .checkpoint import CheckpointStore
from .sampling import RecoverableActor


class InjectedCrash(BaseException):
    """Raised to emulate a deterministic sampler fail-stop."""


def sampler_worker(worker_id, ckpt_names, ckpt_locks, capacity, commands,
                   results):
    actors = {}
    store = None
    crashed = False
    try:
        store = CheckpointStore(
            len(ckpt_names), capacity=capacity,
            names=ckpt_names, locks=ckpt_locks)
        results.put(('ready', os.getpid(), worker_id), timeout=20)
        while True:
            # Resident workers may idle (e.g. after pool shrink); block until
            # the next command or shutdown instead of timing out.
            command = commands.get()
            kind = command[0]
            if kind == 'shutdown':
                break
            if kind == 'init':
                _, actor, switch_plan, state, horizon = command
                collector = RecoverableActor(
                    actor, switch_plan, state=state, horizon=horizon)
                actors[actor] = collector
                seq = store.write(actor, collector.snapshot())
                results.put(('inited', os.getpid(), worker_id, actor,
                             seq, collector.has_pending()), timeout=20)
            elif kind == 'sample':
                _, actor, policy, max_steps, stop_after, crash_kind = command
                collector = actors[actor]
                if stop_after is not None and crash_kind == 'hard':
                    # Mid-fragment fail-stop: run ``stop_after`` steps, each
                    # durably checkpointed, then fail without delivering a
                    # fragment or reaching a boundary.  The replacement
                    # resumes the identical fragment from the in-flight prefix.
                    for _ in range(stop_after):
                        collector.step_once(policy)
                        store.write(actor, collector.snapshot())
                    crashed = True
                    raise InjectedCrash('injected mid-fragment fail-stop')
                steps = 0
                # Honor the fragment's total length cap: when resuming an
                # in-flight fragment the prefix already consumed part of it.
                prefix = len(collector.frag_rows)
                while prefix + steps < max_steps:
                    collector.step_once(policy)
                    store.write(actor, collector.snapshot())
                    steps += 1
                    terminal = collector.frag_rows[-1].terminated \
                        or collector.frag_rows[-1].truncated
                    if terminal:
                        break
                fragment = collector.complete_fragment()
                # Boundary snapshot retains the pending, unacknowledged
                # fragment and must be durable before any message leaves.
                seq = store.write(actor, collector.snapshot())
                envelope = ('fragment', os.getpid(), worker_id, actor,
                            fragment, collector.provenance, seq)
                if crash_kind == 'late_hard':
                    # Deliver the boundary fragment, then fail before any
                    # acknowledgement.  Clean shutdown keeps queue locks sane.
                    results.put(envelope, timeout=20)
                    crashed = True
                    raise InjectedCrash('injected post-delivery fail-stop')
                results.put(envelope, timeout=20)
            elif kind == 'claim':
                # Explicitly re-emit a restored, unacknowledged fragment.
                _, actor = command
                collector = actors[actor]
                if collector.has_pending():
                    fragment = collector.claim_pending()
                    results.put(
                        ('fragment', os.getpid(), worker_id, actor,
                         fragment, collector.provenance,
                         store.latest_sequence(actor)), timeout=20)
                else:
                    results.put(('empty', os.getpid(), worker_id, actor),
                                timeout=20)
            elif kind == 'ack':
                _, actor, identity = command
                collector = actors[actor]
                collector.acknowledge(identity)
                seq = store.write(actor, collector.snapshot())
                results.put(('acked', os.getpid(), worker_id, actor, seq),
                            timeout=20)
            elif kind == 'idle':
                results.put(('idle', os.getpid(), worker_id,
                             tuple(sorted(actors))), timeout=20)
            else:
                raise ValueError(f'unknown worker command {kind!r}')
    except InjectedCrash:
        # Deterministic fail-stop: no error message, just a dead process.
        crashed = True
    except BaseException:  # noqa: BLE001 - genuine error reporting channel
        try:
            results.put(('error', os.getpid(), worker_id,
                         traceback.format_exc()), timeout=1)
        except (queue.Full, OSError, BrokenPipeError):
            pass
    finally:
        # IMPORTANT: ``results`` is the coordinator-owned shared output queue.
        # A worker must never call close()/join_thread() on it: doing so tears
        # down the cross-process feeder/semaphores that every surviving worker
        # still uses, silently dropping their later messages (e.g. acks).
        # Only release this process's checkpoint memory mapping.
        if store is not None:
            store.close()
    if crashed:
        sys.exit(2)
