"""The timeline's arithmetic, without Qt: times to pixels and back, the zoom, the ticks of the ruler, and the turn
under a time."""
from bisect import bisect_right
from dataclasses import dataclass, replace

# The steps between two ticks with a label, in ms: the first that leaves MIN_LABEL_PX between them is taken
STEPS = (100, 200, 500, 1000, 2000, 5000, 10_000, 15_000, 30_000, 60_000, 120_000, 300_000, 600_000, 900_000,
         1_800_000, 3_600_000, 7_200_000, 14_400_000)
MIN_LABEL_PX = 70
MAX_PX_PER_S = 400.0


def clock(ms: float, tenths: bool = False) -> str:
    """m:ss, or h:mm:ss from an hour on; with `tenths`, m:ss.t. A time before zero is zero."""
    whole = max(int(ms), 0)
    h, m, s = whole // 3_600_000, whole // 60_000 % 60, whole // 1000 % 60
    text = f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
    return f"{text}.{whole % 1000 // 100}" if tenths else text


@dataclass(frozen=True)
class Scale:
    """What a width of `width` pixels shows of `duration_ms`: `px_per_s` pixels a second, from `start_ms` on."""
    duration_ms: int
    width: int
    px_per_s: float
    start_ms: float = 0.0

    @classmethod
    def whole(cls, duration_ms: int, width: int) -> "Scale":
        """Everything in the width."""
        return cls(duration_ms, width, cls._least(duration_ms, width))

    @staticmethod
    def _least(duration_ms: int, width: int) -> float:
        return max(width, 1) / max(duration_ms / 1000, 0.001)

    @property
    def visible_ms(self) -> float:
        return 1000 * self.width / self.px_per_s

    @property
    def fits(self) -> bool:
        return self.visible_ms >= self.duration_ms - 0.5

    def x(self, ms: float) -> float:
        return (ms - self.start_ms) * self.px_per_s / 1000

    def ms(self, x: float) -> int:
        """The time under the pixel `x`, kept inside the recording."""
        return round(min(max(self.start_ms + 1000 * x / self.px_per_s, 0), self.duration_ms))

    def _kept(self, px_per_s: float, start_ms: float) -> "Scale":
        least = self._least(self.duration_ms, self.width)
        px_per_s = min(max(px_per_s, least), max(MAX_PX_PER_S, least))
        last = max(self.duration_ms - 1000 * self.width / px_per_s, 0)
        return replace(self, px_per_s=px_per_s, start_ms=min(max(start_ms, 0), last))

    def zoomed(self, factor: float, x: float) -> "Scale":
        """`factor` times closer, the time under the pixel `x` staying under it; never wider than the whole
        recording, never closer than MAX_PX_PER_S."""
        at = self.start_ms + 1000 * x / self.px_per_s
        closer = self._kept(self.px_per_s * factor, 0)
        return closer._kept(closer.px_per_s, at - 1000 * x / closer.px_per_s)

    def moved(self, pixels: float) -> "Scale":
        return self._kept(self.px_per_s, self.start_ms + 1000 * pixels / self.px_per_s)

    def resized(self, width: int) -> "Scale":
        """The same zoom in another width; a scale that showed everything shows everything still."""
        if self.fits:
            return Scale.whole(self.duration_ms, width)
        return replace(self, width=width)._kept(self.px_per_s, self.start_ms)

    def showing(self, ms: float) -> "Scale":
        """Moved so that `ms` is in view: a page on when it leaves by the right, as a playing video does, else just
        enough."""
        if 0 <= self.x(ms) <= self.width:
            return self
        return self._kept(self.px_per_s, ms - (0.05 if self.x(ms) > self.width else 0.5) * self.visible_ms)

    def ticks(self) -> list[tuple[int, bool]]:
        """(time, whether it has a label) of each tick in view: a label every step of STEPS that leaves room for
        it, and four ticks without one between two of them."""
        step = next((s for s in STEPS if s * self.px_per_s / 1000 >= MIN_LABEL_PX), STEPS[-1])
        small = step / 5
        first = int(self.start_ms // small)
        last = int(min(self.start_ms + self.visible_ms, self.duration_ms) // small)
        return [(round(k * small), k % 5 == 0) for k in range(first, last + 1) if k * small >= self.start_ms - 0.5]


def turn_at(turns: list[tuple[int, int]], ms: float) -> int | None:
    """The place in `turns` (in order, not overlapping) of the one that holds `ms`, or None."""
    k = bisect_right(turns, (ms, float("inf"))) - 1
    return k if k >= 0 and turns[k][0] <= ms < turns[k][1] else None


def longest(turns: list[tuple[int, int]]) -> tuple[int, int] | None:
    """The turn to listen to, to know a voice: the longest, the first of them."""
    return max(turns, key=lambda t: t[1] - t[0], default=None)
