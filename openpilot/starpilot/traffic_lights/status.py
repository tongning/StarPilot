"""The newest traffic lights and vehicle sizes, handed to the screen through a small file in memory. Display only."""
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path

from openpilot.common.hardware.hw import Paths
from openpilot.starpilot.traffic_lights.geometry import Light
from openpilot.starpilot.traffic_lights.sizes import Shape
from openpilot.starpilot.traffic_lights.spots import GREEN, RED, YELLOW

VERSION = 3
MAX_AGE_NS = 1_200_000_000
MAX_BYTES = 4096
MAX_SHAPES = 40


def status_path() -> Path:
  return Path(Paths.shm_path()) / f"starpilot-traffic-lights-{os.environ.get('OPENPILOT_PREFIX') or 'default'}.json"


@dataclass(frozen=True)
class RoadStatus:
  lights: list[Light] = field(default_factory=list)
  shapes: dict[int, Shape] = field(default_factory=dict)  # by radar track


def write_status(path: Path, stamp_ns: int, status: RoadStatus) -> None:
  lights = [[light.key, light.color, round(light.bearing, 4), round(light.distance, 1), round(light.height, 1)] for light in status.lights]
  shapes = [[key, round(shape.width, 2), round(shape.height, 2)] for key, shape in status.shapes.items()][:MAX_SHAPES]
  temporary = path.with_suffix(f".{os.getpid()}.tmp")
  temporary.write_text(json.dumps({"version": VERSION, "stamp": stamp_ns, "lights": lights, "shapes": shapes}, separators=(",", ":")))
  os.replace(temporary, path)


def read_status(path: Path, now_ns: int) -> RoadStatus | None:
  """The current status, or None when the finder is not running or its answer is old."""
  try:
    with open(path, "rb") as file:
      raw = file.read(MAX_BYTES + 1)
    document = json.loads(raw) if len(raw) <= MAX_BYTES else None
    if type(document) is not dict or document.get("version") != VERSION or not 0 <= now_ns - document["stamp"] < MAX_AGE_NS:
      return None
    lights = [Light(int(key), str(color), float(bearing), float(distance), float(height))
              for key, color, bearing, distance, height in document["lights"][:6]]
    shapes = {int(key): Shape(float(width), float(height)) for key, width, height in document["shapes"][:MAX_SHAPES]}
  except (OSError, ValueError, TypeError, KeyError):
    return None
  return RoadStatus([light for light in lights if light.color in (RED, YELLOW, GREEN) and
                     all(map(math.isfinite, (light.bearing, light.distance, light.height))) and light.distance > 0],
                    {key: shape for key, shape in shapes.items() if .3 < shape.width < 4 and .3 < shape.height < 6})
