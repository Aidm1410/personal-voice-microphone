from threading import Event, Thread
from queue import Empty, Full, Queue

import numpy as np

from .dsp import RATE


class BufferedInference:
    """Schedules windowed separation against the capture timeline."""

    def __init__(self, separator, block_ms, *, rate=RATE, name="WeSep", prepare=None):
        self.model = separator
        self.blocks = (separator.budget_ms + block_ms - 1) // block_ms
        self.delay = separator.delay + rate * block_ms * self.blocks // 1000
        self.name = name
        self.provider = separator.provider
        self.inbox = Queue(maxsize=self.blocks + 8)
        self.outbox = Queue(maxsize=self.blocks + 8)
        self.cancel = Event()
        self.ready = Event()
        self.epoch = 0
        self.index = 0
        self.pending = None
        self.direct = None
        self.failure = None
        self.missed = 0
        self.queue_full = 0
        self.deadline_missed = 0
        if prepare is None:
            self.ready.set()
        self.worker = Thread(name="windowed-separator", target=self.work, args=(prepare,), daemon=True)
        self.worker.start()

    def reset(self):
        self.epoch += 1
        self.index = 0
        self.pending = None
        self.direct = None
        while True:
            try:
                self.inbox.get_nowait()
            except Empty:
                break

    def close(self):
        self.cancel.set()
        self.worker.join(timeout=2)

    def work(self, prepare):
        last_revision, previous = -1, -1
        try:
            if prepare is not None:
                prepare()
                self.ready.set()
            while not self.cancel.is_set():
                try:
                    revision, index, block = self.inbox.get(timeout=0.05)
                except Empty:
                    continue
                if revision != self.epoch:
                    continue
                if revision != last_revision or index != previous + 1:
                    self.model.reset()
                last_revision, previous = revision, index
                audio, owner, foreign = self.model.process(block)
                result = revision, index, audio, owner, foreign, self.model.direct
                try:
                    self.outbox.put_nowait(result)
                except Full:
                    try:
                        self.outbox.get_nowait()
                    except Empty:
                        continue
                    self.outbox.put_nowait(result)
        except Exception as exc:
            self.failure = exc

    def process(self, block):
        self.direct = None
        if self.failure is not None:
            raise RuntimeError(f"Ошибка модели {self.name}. {self.failure}") from self.failure
        if not self.ready.is_set():
            return np.zeros_like(block), 0.0, 0.0
        try:
            self.inbox.put_nowait((self.epoch, self.index, block))
        except Full:
            self.reset()
            self.missed += 1
            self.queue_full += 1
            self.inbox.put_nowait((self.epoch, self.index, block))
            self.index += 1
            return np.zeros_like(block), 0.0, 0.0
        desired = self.index - self.blocks
        self.index += 1
        while self.pending is None or self.pending[0] != self.epoch or self.pending[1] < desired:
            try:
                self.pending = self.outbox.get_nowait()
            except Empty:
                self.pending = None
                break
        if self.pending and self.pending[0] == self.epoch and self.pending[1] == desired:
            _, _, audio, owner, foreign, self.direct = self.pending
            self.pending = None
            return audio, owner, foreign
        if desired >= 0:
            self.missed += 1
            self.deadline_missed += 1
        return np.zeros_like(block), 0.0, 0.0
