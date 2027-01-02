"""Real vehicle sizes, from how large the camera sees a vehicle and how far the radar says it is.

The radar itself reports no size. At night the camera mostly sees lights and measures too small, so a size only counts
once it is at least that of a small car; until then the vehicle keeps the standard size.
"""
from dataclasses import dataclass, field
import math
from statistics import median

from openpilot.starpilot.traffic_lights.geometry import CAMERA_HEIGHT, PixelDirections

STANDARD = (1.85, 1.5)  # m, width and height of an ordinary car
SMALLEST, LARGEST = (1.65, 1.38), (2.6, 3.9)
MOTORCYCLE = (.9, 1.5)
LENGTH = 4.5  # m, the visible side of a vehicle in the next lane widens its picture
NEAR, FAR = 9.0, 85.0  # m ahead of the camera
LOOKS = 7
FORGET_S = 2.0


@dataclass(frozen=True)
class Shape:
  width: float = STANDARD[0]
  height: float = STANDARD[1]


@dataclass
class Measured:
  seen: float
  widths: list[float] = field(default_factory=list)
  heights: list[float] = field(default_factory=list)
  motorcycle: int = 0


class VehicleSizes:
  def __init__(self):
    self.known: dict[int, Measured] = {}

  def refresh(self, points, now: float) -> None:
    """points: (radar track, x ahead of the camera, y right) in meters."""
    for key, *_ in points:
      if key in self.known:
        self.known[key].seen = now
    self.known = {key: value for key, value in self.known.items() if now - value.seen < FORGET_S}

  def wanted(self, points) -> bool:
    """Is there a vehicle in view that still needs a size?"""
    return any(NEAR < x < FAR and abs(y) < .28 * x and len(self.known[key].heights if key in self.known else ()) < 3 for key, x, y in points)

  def observe(self, boxes, points, directions: PixelDirections, crop, now: float) -> None:
    """boxes: (kind, x1, y1, x2, y2) in full-frame pixels from one picture, points: the radar at that moment."""
    for box in boxes:
      kind, x1, y1, x2, y2 = box
      if x1 < crop[0] + 6 or x2 > crop[2] - 6 or y1 < crop[1] + 6 or y2 > crop[3] - 6 or self._hidden(box, boxes):
        continue
      bearing, _ = directions.direction((x1 + x2) / 2, y2)
      _, low = directions.direction((x1 + x2) / 2, y2)
      spread = max(.012, .3 * (x2 - x1) / directions.focal)
      near = [(abs(math.atan2(y, x) - bearing), key, x, y) for key, x, y in points if NEAR < x < FAR and abs(math.atan2(y, x) - bearing) < spread]
      if not near or low >= -.004:
        continue
      on_road = CAMERA_HEIGHT / math.tan(-low)  # distance at which the tires touch a flat road
      _, _, x, y = min(near, key=lambda item: abs(item[2] - on_road))
      if not .65 < on_road / x < 1.5:
        continue
      # The near side of a vehicle in another lane also shows, which widens its box toward the middle of the picture.
      flank = LENGTH * max(0.0, abs(x * math.tan(bearing)) - STANDARD[0] / 2) / (x + LENGTH)
      width = (x2 - x1) * x / directions.focal - flank
      height = (y2 - y1) * x / directions.focal
      # One vehicle often returns several radar points. All of them get its size.
      for _, key, px, py in near:
        if abs(px - x) < 4 and abs(py - y) < .9:
          self._add(key, kind, width, height, now)

  def _add(self, key: int, kind: str, width: float, height: float, now: float) -> None:
    entry = self.known.setdefault(key, Measured(now))
    entry.motorcycle += 1 if kind == "motorcycle" else -1 if entry.motorcycle else 0
    if .5 < width < 3.4 and .8 < height < 4.5:
      entry.widths = [*entry.widths, width][-LOOKS:]
      entry.heights = [*entry.heights, height][-LOOKS:]

  @staticmethod
  def _hidden(box, boxes) -> bool:
    """Is this vehicle partly behind a nearer one? Then its box is too small."""
    _, x1, y1, x2, y2 = box
    for other in boxes:
      if other is not box and other[4] > y2 + 2:
        covered = max(0.0, min(x2, other[3]) - max(x1, other[1])) * max(0.0, min(y2, other[4]) - max(y1, other[2]))
        if covered > .08 * (x2 - x1) * (y2 - y1):
          return True
    return False

  def shapes(self) -> dict[int, Shape]:
    """Every radar track with a trustworthy measurement."""
    result = {}
    for key, entry in self.known.items():
      if entry.motorcycle >= 2:
        result[key] = Shape(*MOTORCYCLE)
      elif len(entry.heights) >= 2:
        width, height = median(entry.widths), median(entry.heights)
        if width >= SMALLEST[0] - .15 and height >= SMALLEST[1] - .08:
          result[key] = Shape(min(max(width, SMALLEST[0]), LARGEST[0]), min(max(height, SMALLEST[1]), LARGEST[1]))
    return result
