"""The newest traffic lights, handed from the finder to the screen through a small file in memory. Display only."""
import json
import math
import os
from pathlib import Path

from openpilot.common.hardware.hw import Paths
from openpilot.starpilot.traffic_lights.geometry import Light
from openpilot.starpilot.traffic_lights.spots import GREEN, RED, YELLOW

VERSION = 1
MAX_AGE_NS = 1_200_000_000
MAX_BYTES = 4096


def status_path() -> Path:
  return Path(Paths.shm_path()) / f"starpilot-traffic-lights-{os.environ.get('OPENPILOT_PREFIX') or 'default'}.json"


def write_lights(path: Path, stamp_ns: int, lights: list[Light]) -> None:
  rows = [[light.key, light.color, round(light.bearing, 4), round(light.distance, 1), round(light.height, 1)] for light in lights]
  temporary = path.with_suffix(f".{os.getpid()}.tmp")
  temporary.write_text(json.dumps({"version": VERSION, "stamp": stamp_ns, "lights": rows}, separators=(",", ":")))
  os.replace(temporary, path)


def read_lights(path: Path, now_ns: int) -> list[Light] | None:
  """The current lights, or None when the finder is not running or its answer is old."""
  try:
    with open(path, "rb") as file:
      raw = file.read(MAX_BYTES + 1)
    document = json.loads(raw) if len(raw) <= MAX_BYTES else None
    if type(document) is not dict or document.get("version") != VERSION or not 0 <= now_ns - document["stamp"] < MAX_AGE_NS:
      return None
    lights = [Light(int(key), str(color), float(bearing), float(distance), float(height))
              for key, color, bearing, distance, height in document["lights"][:6]]
  except (OSError, ValueError, TypeError, KeyError):
    return None
  return [light for light in lights if light.color in (RED, YELLOW, GREEN) and
          all(map(math.isfinite, (light.bearing, light.distance, light.height))) and light.distance > 0]
