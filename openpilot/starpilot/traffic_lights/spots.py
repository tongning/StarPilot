"""Find lit red and green lamps in a camera frame by color alone. Cheap enough to run several times a second."""
from dataclasses import dataclass

import numpy as np

RED, YELLOW, GREEN = "red", "yellow", "green"
MIN_PIXELS, MAX_SIDE = 5, 44  # in the half-size color plane
MIN_LIGHT = 85
CORE_LIGHT = 175  # a bright lamp burns out to white in the middle, which then has no color of its own
CORE_REACH = 13  # half-size pixels; burned-out pixels this close to the colored ring belong to the lamp
BACKGROUND, RED_ID, YELLOW_ID, GREEN_ID = range(4)
COLORED_SHARE = .42  # of a lamp's pixels. White signs and street lamps have only a thin tinted edge.
HALO = {"red": 50, "green": -24}  # Cr around a burned-out lamp at night. Recorded lamps: +82 to +102; other lights: under +40.
HALO_PIXELS = 3


def _color_table() -> np.ndarray:
  """Lamp color for every chroma pair, indexed by Cb + 256 * Cr. Recorded green lamps are cyan; amber has far less blue than red."""
  cb, cr = np.meshgrid(np.arange(256) - 128, np.arange(256) - 128)
  table = np.zeros((256, 256), dtype=np.uint8)
  table[(cr > 24) & (cb < 14) & (cb > -.72 * cr)] = RED_ID
  table[(cr > 6) & (cb < -24) & (cb <= -.72 * cr)] = YELLOW_ID
  table[(cr < -17) & (cb > -26)] = GREEN_ID
  return table.ravel()


COLOR_TABLE = _color_table()


@dataclass(frozen=True)
class Spot:
  color: str
  x: float  # full-frame pixels, center
  y: float
  width: float
  height: float


def find_spots(cv2, luma: np.ndarray, chroma: np.ndarray, top: int, bottom: int, limit: int = 24) -> list[Spot]:
  """luma: full-size plane. chroma: half-size interleaved (U, V). Rows are full-frame; only top to bottom is searched."""
  first, last = max(0, top // 2), min(chroma.shape[0], bottom // 2)
  if last - first < 4:
    return []
  pairs = np.ascontiguousarray(chroma[first:last]).view(np.uint16)[:, :, 0]  # Cb in the low byte, Cr in the high byte
  classes = COLOR_TABLE[pairs]
  light = luma[2 * first:2 * last:2, :2 * classes.shape[1]:2]
  classes[light <= MIN_LIGHT] = BACKGROUND
  cores = cv2.compare(np.ascontiguousarray(light), CORE_LIGHT, cv2.CMP_GT)
  reach = np.ones((CORE_REACH, CORE_REACH), dtype=np.uint8)
  spots: list[Spot] = []
  for color, value in ((RED, RED_ID), (GREEN, GREEN_ID), (YELLOW, YELLOW_ID)):
    mask = cv2.compare(classes, value, cv2.CMP_EQ)
    if cv2.countNonZero(mask) < MIN_PIXELS:
      continue
    joined = mask | cv2.bitwise_and(cores, cv2.dilate(mask, reach)) if color != YELLOW else mask
    found, glows = _blobs(cv2, joined, color, first, real=lambda *blob, mask=mask, color=color: _is_lamp(cv2, blob, mask, cores, chroma, first, color))
    for x, y, width, height in glows:
      core = np.ascontiguousarray(cores[y:y + height, x:x + width])
      if cv2.countNonZero(core) >= MIN_PIXELS:
        found += _blobs(cv2, core, color, first + y, x)[0]
    spots += [spot for _, spot in sorted(found, key=lambda item: -item[0])[:limit]]
  return spots


def _is_lamp(cv2, blob, mask, cores, chroma, first: int, color: str) -> bool:
  x, y, width, height, area = blob
  if cv2.countNonZero(np.ascontiguousarray(mask[y:y + height, x:x + width])) >= COLORED_SHARE * area:
    return True
  if color not in HALO:
    return False
  rows, columns = slice(max(0, y - HALO_PIXELS), y + height + HALO_PIXELS), slice(max(0, x - HALO_PIXELS), x + width + HALO_PIXELS)
  around = cores[rows, columns] == 0
  tint = chroma[first:first + cores.shape[0]][rows, columns, 1][around]
  middle = float(np.median(tint)) - 128 if tint.size >= 12 else 0.0
  return middle > HALO[color] if color == RED else middle < HALO[color]


def _blobs(cv2, mask, color: str, top: int, left: int = 0, real=None):
  """Lamp-shaped blobs as (area, Spot), and the boxes of colored blobs too large to be a lamp."""
  _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
  found, glows = [], []
  for (x, y, width, height, area), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
    if area < MIN_PIXELS:
      continue
    if width > MAX_SIDE or height > MAX_SIDE:
      glows.append((int(x), int(y), int(width), int(height)))
    elif .45 <= width / height <= 2.2 and area >= .30 * width * height and (real is None or real(x, y, width, height, area)):
      found.append((int(area), Spot(color, 2 * (float(cx) + left) + 1, 2 * (float(cy) + top) + 1, 2. * width, 2. * height)))
  return found, glows
