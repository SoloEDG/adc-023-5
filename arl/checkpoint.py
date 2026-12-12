"""Lock-free shared-memory checkpoint slots.

Each actor owns one fixed-size slot holding its newest recoverable state.
The concurrency model guarantees a *single writer per slot at a time*: a
sampler process owns its actors, and a replacement process starts writing a
slot only after the previous owner has been confirmed dead.  The coordinator
only reads.  There is therefore no genuine write-write contention, so a
cross-process lock -- which a hard ``os._exit`` could leave permanently held
-- is unnecessary on the data path.

Torn reads are ruled out structurally instead:

* the payload is written first and the commit header (monotonic sequence,
  payload length, SHA-256 digest) is written last, so any reader that sees a
  committed header also sees the full matching payload;
* readers validate the digest and require the sequence number to be stable
  across two reads, retrying on the rare in-flight boundary.

Sequence numbers are read from shared memory (not kept as a per-process
counter) so they stay monotonic across replacement processes.
"""
import hashlib
import multiprocessing as mp
import multiprocessing.shared_memory
import struct
import time
import uuid
from .recovery import dumps, loads

_HEADER = struct.Struct('qq32s')  # sequence, payload length, digest
_EMPTY_SEQ = -1
_READ_TRIES = 100


class CheckpointStore:
    def __init__(self, actors, capacity=1 << 18, ctx=None, *,
                 names=None, locks=None):
        if actors <= 0 or capacity <= _HEADER.size:
            raise ValueError('invalid checkpoint store sizing')
        self.actors = actors
        self.capacity = capacity
        self.ctx = ctx or mp.get_context('spawn')
        if names is None:
            tag = uuid.uuid4().hex
            self.names = [f'arl-ckpt-{tag}-{i}' for i in range(actors)]
            self._shm = [mp.shared_memory.SharedMemory(
                create=True, size=capacity, name=n) for n in self.names]
            self._owner = True
            for shm in self._shm:
                shm.buf[:_HEADER.size] = _HEADER.pack(
                    _EMPTY_SEQ, 0, b'\x00' * 32)
        else:
            # Backwards-compatible attach: locks are no longer used.
            self.names = list(names)
            self._shm = [mp.shared_memory.SharedMemory(name=n)
                         for n in self.names]
            self._owner = False
        # Retained only so older call sites that pass locks keep working.
        self.locks = locks
        self.closed = False

    def _header(self, actor):
        return _HEADER.unpack(bytes(self._shm[actor].buf[:_HEADER.size]))

    def write(self, actor, state):
        blob = dumps(state)
        if len(blob) > self.capacity - _HEADER.size:
            raise OverflowError('checkpoint payload exceeds slot capacity')
        digest = hashlib.sha256(blob).digest()
        shm = self._shm[actor]
        # Monotonic sequence sourced from shared state, not a local counter,
        # so a replacement process continues the ordering.
        current_seq, _, _ = self._header(actor)
        seq = max(0, current_seq + 1) if current_seq != _EMPTY_SEQ else 0
        # Payload first, commit header last.
        shm.buf[_HEADER.size:_HEADER.size + len(blob)] = blob
        shm.buf[:_HEADER.size] = _HEADER.pack(seq, len(blob), digest)
        return seq

    def read(self, actor):
        shm = self._shm[actor]
        for _ in range(_READ_TRIES):
            seq, length, digest = self._header(actor)
            if seq == _EMPTY_SEQ or length <= 0:
                return None
            if length > self.capacity - _HEADER.size:
                time.sleep(0.001)
                continue
            blob = bytes(shm.buf[_HEADER.size:_HEADER.size + length])
            # A torn header/payload fails the digest; require a stable
            # sequence on the repeated header read before accepting.
            seq2, _, _ = self._header(actor)
            if seq2 == seq and \
                    hashlib.sha256(blob).digest() == digest:
                return seq, digest.hex(), loads(blob)
            time.sleep(0.001)
        raise RuntimeError('torn or corrupted checkpoint payload')

    def latest_sequence(self, actor):
        return self._header(actor)[0]

    def attach_kwargs(self):
        return {'names': self.names, 'locks': self.locks}

    def close(self):
        if self.closed:
            return
        self.closed = True
        for shm in self._shm:
            shm.close()
            if self._owner:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
