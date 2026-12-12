"""End-to-end takeover scenario over the externally fixed plan.

The run replays the frozen switch plan with a real spawn pool, injects
deterministic fail-stop faults at chosen positions, takes over inside real
replacement processes and drives every learner round through the same fixed
batch membership and submission order as the golden reference.

Delivery model: a completed fragment stays *pending delivery* in the durable
boundary snapshot until acknowledged.  After a fail-stop the replacement
process re-emits that exact fragment; if the dead process also left a late
message, both reach the ledger, which keeps one consistent content per
position and quarantines any conflict.  Mid-fragment faults resume only the
unconfirmed suffix, never resampling delivered transitions.
"""
from dataclasses import asdict

from .coordinator import FaultSpec, FragmentLedger, SamplingPool
from .learner import TrainState, update
from .publication import Publisher


def _partition(actors, workers):
    """Assign actors round-robin to ``workers`` initial processes."""
    slots = [[] for _ in range(workers)]
    for actor in range(actors):
        slots[actor % workers].append(actor)
    return [s for s in slots if s]


def _golden_version(plan, round_index, actor):
    return next(f.version for f in plan.golden_fragments[round_index]
                if f.actor == actor)


def _apply_poison(record, poisoned):
    """Swap in a test-only conflicting fragment for a position."""
    fragment = record['fragment']
    if fragment.identity in poisoned:
        fragment = poisoned[fragment.identity]
        record['fragment'] = fragment
    return fragment


def run_takeover(plan, faults=(), target_pool_size=None, poisoned=None,
                 grow=False):
    """Run the full plan under injected faults.

    ``faults``     -- iterable of FaultSpec, at most one pending per round;
    ``target_pool_size`` -- post-takeover pool width (shrink 4->2 / grow 4->6);
    ``grow``       -- when True each takeover spawns a dedicated replacement
                      process so the pool expands toward ``target_pool_size``;
    ``poisoned``   -- test-only mapping identity -> tampered Fragment used to
                      prove conflict quarantine blocks the affected update.
    """
    poisoned = dict(poisoned or {})
    faults_by_round = {}
    for fault in faults:
        faults_by_round.setdefault(fault.round_index, []).append(fault)
    ledger = FragmentLedger()
    actors = plan.actors
    # Pool starts one process per actor unless an explicit shrink is wanted.
    if target_pool_size is not None and not grow \
            and target_pool_size < actors:
        initial_workers = target_pool_size
    else:
        initial_workers = actors
    pending = set()
    delivered = {}          # actor -> delivery record for the round
    # Faults not yet consumed by a takeover, keyed by actor.  A late fault's
    # process can die only after its fragment round has completed, so the dead
    # process may be detected one round later; carrying the fault here keeps
    # the takeover's true mode instead of mislabelling it an orphan.
    outstanding_faults = {}
    for f in faults:
        outstanding_faults.setdefault(f.actor, f)
    train_state = TrainState()
    publisher = Publisher(train_state.policy)
    reports = []
    with SamplingPool(actors, plan, plan.horizon) as pool:
        pool._grow = grow
        pool.initial_pool(_partition(actors, initial_workers))
        initial_pids = tuple(sorted(pool.worker_pids.values()))
        for round_index, identities in enumerate(plan.batches):
            ledger.register_round(round_index, identities)
            round_faults = {f.actor: f for f in faults_by_round.get(
                round_index, ())}
            # Fixed batch membership; submission order follows plan order.
            for identity in identities:
                actor = identity[0]
                policy = plan.policy(_golden_version(plan, round_index,
                                                      actor))
                pool.request_sample(actor, policy,
                                    fault=round_faults.get(actor))
                pending.add(actor)
            while pending:
                # Any pending actor whose host died is recovered first: the
                # injected fault kills one worker, which may orphan its other
                # co-located actors even though they had no fault of their own.
                dead_actors = [a for a in pending
                               if pool.is_dead(pool.actor_owner[a])]
                if dead_actors:
                    # Prefer the actor that carries the injected fault so its
                    # takeover event keeps the true fault mode; co-located
                    # actors are then reconciled as orphans in the same move.
                    actor = next((a for a in dead_actors
                                  if a in round_faults), dead_actors[0])
                else:
                    actor = next(iter(pending))
                owner = pool.actor_owner[actor]
                if pool.is_dead(owner):
                    # Prefer the injected fault (current round or carried over
                    # from a prior round); only a genuinely co-located victim
                    # is labelled an orphan.
                    fault = round_faults.get(actor) \
                        or outstanding_faults.get(actor) \
                        or FaultSpec(round_index, actor, 0, mode='orphan')
                    outstanding_faults.pop(actor, None)
                    replacement = None
                    if not grow and target_pool_size is not None \
                            and target_pool_size < actors:
                        # Shrink mode: always consolidate onto a surviving
                        # resident rather than spawning a replacement.
                        replacement = next(
                            (w for w in pool.alive_workers()
                             if w != owner), None)
                    event, state, _late, late_by_actor, take_events = \
                        pool.takeover(
                            fault, replacement_worker_id=replacement)
                    # Reconcile every migrated actor, not only the faulty one.
                    for te in take_events:
                        migrant = te.actor
                        if migrant not in pending:
                            continue
                        mstate = pool.store.read(migrant)[2]
                        if migrant in late_by_actor:
                            rec = _as_record(late_by_actor[migrant])
                            fragment = _apply_poison(rec, poisoned)
                            rec['verdict'] = ledger.admit(
                                fragment, rec['provenance'],
                                ('late', rec['pid'], rec['seq']))
                            delivered.setdefault(migrant, rec)
                        if not mstate.frag_complete:
                            # Mid-fragment: re-execute only the unconfirmed
                            # suffix of the same fragment, keeping the version
                            # it was opened with (uninterrupted behavior).
                            version = mstate.frag_version
                            pool.request_sample(
                                migrant, plan.policy(version))
                        else:
                            # Boundary (e.g. late fail-stop): the replacement
                            # re-emits the *previous* round's already delivered
                            # fragment for single-content reconciliation, then
                            # retires it.  That old fragment does not satisfy
                            # the current round, so the replacement must now
                            # sample the current-round fragment fresh, and the
                            # actor stays pending until it is collected.
                            message = pool.claim_pending(migrant)
                            if message is not None:
                                rec = _as_record(message)
                                fragment = _apply_poison(rec, poisoned)
                                rec['verdict'] = ledger.admit(
                                    fragment, rec['provenance'],
                                    ('replacement', rec['pid'], rec['seq']))
                                pool.acknowledge(migrant, fragment.identity)
                            # Open and sample the current-round fragment under
                            # the version the external plan pins for it.
                            current_version = _golden_version(
                                plan, round_index, migrant)
                            pool.request_sample(
                                migrant, plan.policy(current_version))
                    if grow and target_pool_size is not None:
                        # Add real idle resident processes to reach the wider
                        # pool width (4 -> 6).  They host no actor, so they
                        # never fabricate transitions.
                        pool.reach_width(target_pool_size)
                    continue
                try:
                    record = pool.get_fragment(actor)
                except ProcessLookupError:
                    # The owner failed while another actor was delivering;
                    # the next loop iteration detects it and takes over.
                    continue
                pending.discard(actor)
                fragment = _apply_poison(record, poisoned)
                record['verdict'] = ledger.admit(
                    fragment, record['provenance'],
                    ('fresh', record['pid'], record['seq']))
                delivered[actor] = record
            # Fixed submission order; one consistent content per position.
            if ledger.round_ready(round_index):
                batch = ledger.round_fragments(round_index)
                train_state, results = update(train_state, batch)
                publisher.publish(train_state.policy)
                published = True
                # Confirm delivery so pending snapshots can be retired.
                for fragment in batch:
                    pool.acknowledge(fragment.actor, fragment.identity)
            else:
                # Content conflict: the affected update is not published, but
                # all previously confirmed rounds stay valid.
                results = ()
                published = False
            reports.append({
                'round': round_index,
                'published': published,
                'version': train_state.policy.version,
                'identities': list(identities),
                'verdicts': {str(a): delivered[a]['verdict']
                             for a in sorted(delivered)},
                'pids': {str(a): delivered[a]['pid']
                         for a in sorted(delivered)},
                'loss': [r.loss for r in results],
                'counts': [r.count for r in results]})
            delivered.clear()
        final_pids = tuple(sorted(
            pid for wid, pid in pool.worker_pids.items()
            if pool.workers[wid].is_alive()))
        events = [asdict(e) for e in pool.events]
    return {
        'train_state': train_state,
        'ledger': ledger,
        'reports': reports,
        'events': events,
        'initial_pids': initial_pids,
        'final_pids': final_pids,
        'initial_workers': initial_workers,
        'final_workers': len(final_pids)}


def _as_record(message):
    _, pid, worker_id, actor, fragment, provenance, seq = message
    return {'pid': pid, 'worker_id': worker_id, 'actor': actor,
            'fragment': fragment, 'provenance': provenance, 'seq': seq}
