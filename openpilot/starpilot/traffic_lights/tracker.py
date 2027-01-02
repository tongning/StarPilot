"""Follow colored spots between frames and keep the ones the detector confirmed as traffic lights."""
from dataclasses import dataclass, field
import math

from openpilot.starpilot.traffic_lights.spots import GREEN, RED, YELLOW, Spot

MATCH_PIXELS = 34.
LOST_S = 1.0
LOST_STOPPED_S = 4.0  # a stopped car's view does not move, so a briefly hidden or glaring lamp is still there
CHECK_AGAIN_S = 4.0  # an unconfirmed spot gets another look this often, since lights grow as they approach
MAX_CHECKS = 6
LAMP_GAP = 5.5  # red to green distance in lamp sizes when a light changes
COLOR_CHANGE = 1000.  # only when no spot of the old color is left


@dataclass
class Track:
  key: int
  color: str
  x: float
  y: float
  size: float
  seen: float
  born: float
  hits: int = 1
  confirmed: bool = False
  score: float = 0.
  checks: int = 0
  checked_at: float = -math.inf
  amber_looks: int = 0
  history: list[tuple[float, float, float]] = field(default_factory=list)  # (time, x, y) for late detector results


class SpotTracker:
  def __init__(self):
    self.tracks: list[Track] = []
    self._next = 0

  def reset(self):
    self.tracks.clear()

  def update(self, spots: list[Spot], now: float, stopped: bool = False) -> None:
    free = list(spots)
    for track in sorted(self.tracks, key=lambda t: (not t.confirmed, -t.hits)):
      best, best_cost = None, math.inf
      for spot in free:
        size = max(spot.width, spot.height)
        dx, dy = abs(spot.x - track.x), spot.y - track.y
        same = spot.color == track.color
        if same:
          near = math.hypot(dx, dy) < MATCH_PIXELS + .8 * track.size and .35 < size / max(track.size, 1.) < 2.8
        else:
          # Another lamp of the same housing: straight above or below. Amber only follows green.
          lamp = max(track.size, 6.)
          near = (track.confirmed and dx < .9 * lamp + 6 and abs(dy) < LAMP_GAP * lamp + 6 and
                  (spot.color != YELLOW or track.color == GREEN and -3.5 * lamp < dy < -.35 * lamp) and
                  (spot.color != GREEN or track.color == RED and dy > -6) and (spot.color != RED or dy < 6))
        cost = math.hypot(dx, dy) + (0 if same else COLOR_CHANGE - 2 * min(size, 90.))  # the new lamp is the big one, not a glint
        if near and cost < best_cost:
          best, best_cost = spot, cost
      if best is None:
        continue
      free.remove(best)
      changed = best.color != track.color
      if changed and best.color == YELLOW and track.amber_looks == 0:
        # Blur in a turn can look amber once. Wait for a second look before calling it yellow.
        track.amber_looks, track.seen = 1, now
        continue
      track.amber_looks = 0
      track.color, track.x, track.y = best.color, best.x, best.y
      size = max(best.width, best.height)
      track.size = size if changed else track.size + .5 * (size - track.size)
      track.seen, track.hits = now, track.hits + 1
      track.history = [*(h for h in track.history if now - h[0] < 3.), (now, best.x, best.y)]
    for spot in free:
      if spot.color != YELLOW:  # a lone amber spot is usually a walk signal, a lamp or a turn signal
        self._next += 1
        self.tracks.append(Track(self._next, spot.color, spot.x, spot.y, max(spot.width, spot.height), now, now, history=[(now, spot.x, spot.y)]))
    self.tracks = [t for t in self.tracks if now - t.seen < (LOST_STOPPED_S if stopped and t.confirmed else LOST_S)]

  def to_check(self, now: float) -> list[Track]:
    """Spots worth a detector look, most promising first."""
    waiting = [t for t in self.tracks if not t.confirmed and t.hits >= 2 and t.seen == now and t.checks < MAX_CHECKS and
               now - t.checked_at > CHECK_AGAIN_S * (t.checks > 0)]
    return sorted(waiting, key=lambda t: (t.checks, -t.size))

  def fresh(self, now: float) -> bool:
    """Did a spot just appear that will soon need a look?"""
    return any(not t.confirmed and t.checks == 0 and now - t.born < 1.0 for t in self.tracks)

  def apply(self, boxes: list[tuple[float, float, float, float, float]], taken_at: float, crop: tuple[float, float, float, float]) -> None:
    """boxes: detector results in full-frame pixels for the picture taken at taken_at. crop: the area it looked at."""
    for track in self.tracks:
      past = min(track.history, key=lambda h: abs(h[0] - taken_at))
      if abs(past[0] - taken_at) > .3 or not (crop[0] < past[1] < crop[2] and crop[1] < past[2] < crop[3]):
        continue
      if not track.confirmed:
        track.checks += 1
        track.checked_at = taken_at
      margin = 2 + .15 * track.size
      for score, x1, y1, x2, y2 in boxes:
        inside = x1 - margin < past[1] < x2 + margin and y1 - margin < past[2] < y2 + margin
        # A light housing holds the lamp; a big box around a small distant spot is something else.
        if inside and track.size < 2.2 * (x2 - x1) and (y2 - y1) < 9 * max(track.size, 6.):
          track.confirmed, track.score = True, max(track.score, score)

  def lights(self) -> list[Track]:
    return [t for t in self.tracks if t.confirmed]
