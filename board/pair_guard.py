"""Shared by the CanMV candidate and the PC simulator. No startup side effects."""
from settings import CAPTURE_TIMEOUT_MS

FRAME_LIMIT = 2000
PREVIEW_MS = 500
HEALTH_MS = 1000
PAIR_MS = 3000
STABLE_PAIR_MS = 11000
GATE = 0.38
LESION = 0.50


class SlowFrame(RuntimeError):
    pass


def check_duration(clock, start):
    elapsed = clock.ticks_diff(clock.ticks_ms(), start)
    if not 0 <= elapsed <= FRAME_LIMIT:
        raise SlowFrame('slow frame or invalid clock')
    return elapsed


class Guard:
    def __init__(self, io, clock):
        self.io = io
        self.clock = clock
        self.disabled = 0
        self.good = self.rejected = 0
        self.last = self.reference = None
        self.earliest = 0
        self.next_infer = 0
        self.elapsed = 0
        self.tick = clock.ticks_ms()

    def advance(self):
        now = self.clock.ticks_ms()
        dt = self.clock.ticks_diff(now, self.tick)
        if dt < 0:
            raise RuntimeError('invalid clock interval')
        self.tick = now
        self.elapsed += dt
        return now

    def invalid(self):
        self.good = 0
        self.last = self.reference = None
        self.next_infer = self.earliest
        self.rejected = min(6, self.rejected + 1)
        if self.rejected == 6:
            self.io.release()

    def classify(self, frame, start):
        # Store scalar scores only. Never retain an output view owned by a KPU.
        gate = lesion = None
        try:
            self.io.prepare(frame)
            check_duration(self.clock, start)
            if not self.io.active:
                self.io.load(1)
                check_duration(self.clock, start)
            gate = self.io.score()
            if not 0 <= gate <= 1:
                raise ValueError('invalid gate')
        except SlowFrame:
            raise
        except Exception as exc:
            print('health disabled', exc)
            self.disabled = 1
        if self.disabled == 1:
            self.io.release()
            return ('unavailable', None, None)
        check_duration(self.clock, start)
        if gate < GATE:
            return ('healthy', gate, None)
        if self.disabled == 2:
            return ('unhealthy', gate, None)
        # Drop the first KPU but retain the same unmodified model input tensor.
        self.io.unload()
        check_duration(self.clock, start)
        try:
            self.io.load(2)
            check_duration(self.clock, start)
            lesion = self.io.score()
            if not 0 <= lesion <= 1:
                raise ValueError('invalid lesion score')
        except SlowFrame:
            raise
        except Exception as exc:
            print('symptom classifier disabled', exc)
            self.disabled = 2
        self.io.unload()
        if self.disabled == 2:
            return ('unhealthy', gate, None)
        return ('lesion' if lesion >= LESION else 'wilt', gate, lesion)

    def process(self, frame, metrics, start):
        if metrics['status'] != 'ok':
            self.invalid()
            return ('reframe', None, None), False
        self.rejected = 0
        self.good = min(2, self.good + 1)
        if self.disabled == 1:
            return ('unavailable', None, None), False
        # Area and greenness only control cadence. They never supply a new label.
        area = metrics.get('leaf_px')
        green = metrics.get('green_pct')
        comparable = area is not None and green is not None
        if self.reference is not None:
            old_area, old_green = self.reference
            if (not comparable or abs(area - old_area) > old_area * 0.05
                    or abs(green - old_green) > 3.0):
                self.reference = self.last = None
                self.next_infer = self.earliest
        if self.good < 2 or self.elapsed < self.next_infer:
            return self.last or ('waiting', None, None), False
        previous = self.last
        self.last = self.classify(frame, start)
        check_duration(self.clock, start)
        gap = PAIR_MS if self.last[0] in ('wilt', 'lesion') else HEALTH_MS
        self.earliest = self.elapsed + gap
        self.next_infer = self.earliest
        if (gap == PAIR_MS and previous is not None and previous[0] == self.last[0]
                and comparable and self.reference is not None):
            self.next_infer = self.elapsed + STABLE_PAIR_MS
        self.reference = (area, green) if comparable else None
        return self.last, True


def run_loop(io, clock, preview_only=False):
    """Hardware initialization and final camera cleanup belong to the caller."""
    guard = Guard(io, clock)
    failures = 0
    try:
        while io.running():
            start = guard.advance()
            try:
                frame = io.capture(CAPTURE_TIMEOUT_MS)
                if frame is None:
                    raise RuntimeError('empty capture')
            except RuntimeError:
                guard.invalid()
                failures += 1
                if failures >= 3:
                    raise RuntimeError('camera timeout limit')
                clock.sleep_ms(250)
                continue
            failures = 0
            check_duration(clock, start)
            if preview_only:
                io.display(frame, None, None, False)
                check_duration(clock, start)
            else:
                metrics = io.measure(frame)
                check_duration(clock, start)
                result, fresh = guard.process(frame, metrics, start)
                io.display(frame, metrics, result, fresh)
                check_duration(clock, start)
            frame = None
            io.collect()
            spent = clock.ticks_diff(clock.ticks_ms(), start)
            if spent < 0:
                raise RuntimeError('invalid cycle duration')
            clock.sleep_ms(max(50, PREVIEW_MS - spent))
    finally:
        io.release()

