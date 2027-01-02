"""Directions of camera pixels relative to the road, and which lights belong to the next intersection."""
from dataclasses import dataclass, replace
import math

import numpy as np

from openpilot.common.transformations.camera import view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler

CAMERA_HEIGHT = 1.22  # m
LIGHT_HEIGHT = 5.4  # m, the usual height of a lamp over the road. Distances from it are approximate.
MIN_ELEVATION = math.radians(1.4)
MAX_BEARING = math.radians(21)
MIN_DISTANCE, MAX_DISTANCE = 8.0, 150.0


@dataclass(frozen=True)
class Light:
  key: int
  color: str
  bearing: float  # rad, right of the road direction
  distance: float  # m ahead of the camera, shared by one intersection
  height: float  # m over the road


class PixelDirections:
  def __init__(self, focal: float, center: tuple[float, float], rpy):
    # Same axes as modelV2: x ahead, y right, z down.
    self.road_from_view = (view_frame_from_device_frame @ rot_from_euler(rpy)).T
    self.view_from_road = self.road_from_view.T
    self.focal, self.center = focal, center

  def direction(self, x: float, y: float) -> tuple[float, float]:
    """(bearing to the right, elevation) in radians."""
    ray = self.road_from_view @ np.array([(x - self.center[0]) / self.focal, (y - self.center[1]) / self.focal, 1.0])
    return math.atan2(ray[1], ray[0]), math.atan2(-ray[2], math.hypot(ray[0], ray[1]))

  def row(self, elevation: float) -> float:
    """Image row of this elevation straight ahead."""
    view = self.view_from_road @ np.array([math.cos(elevation), 0.0, -math.sin(elevation)])
    return self.center[1] + self.focal * view[1] / view[2]


class Approach:
  """A steady distance to the next intersection: counts down with the car and is corrected by what the camera sees."""
  MISSING_S, DISAGREE_S, PASSED = 1.5, 2.0, 7.0

  def __init__(self):
    self.reset()

  def reset(self):
    self.distance: float | None = None
    self.seen = self.disagree_since = -math.inf

  def update(self, lights: list[Light], v_ego: float, dt: float, now: float) -> list[Light]:
    if self.distance is not None:
      self.distance -= max(0.0, v_ego) * dt
      if now - self.seen > self.MISSING_S or self.distance < self.PASSED:
        self.reset()
    if not lights:
      return []
    measured = lights[0].distance
    if self.distance is None:
      self.distance, self.disagree_since = measured, -math.inf
    elif abs(measured - self.distance) < .3 * self.distance + 4:
      self.distance += min(1.0, 1.2 * dt) * (measured - self.distance)
      self.disagree_since = -math.inf
    elif self.disagree_since == -math.inf:
      self.disagree_since = now  # often one missing lamp; the light did not really jump
    elif now - self.disagree_since > self.DISAGREE_S and v_ego > 1.0:
      self.distance, self.disagree_since = measured, -math.inf
    self.seen = now
    return [replace(light, distance=self.distance) for light in lights]


def next_lights(tracks, directions: PixelDirections) -> list[Light]:
  """The lights of the nearest intersection ahead, from confirmed tracks."""
  heads = []
  for track in tracks:
    bearing, elevation = directions.direction(track.x, track.y)
    if elevation >= MIN_ELEVATION and abs(bearing) <= MAX_BEARING:
      heads.append((track, bearing, elevation))
  if not heads:
    return []
  highest = max(elevation for _, _, elevation in heads)
  # A later intersection hangs clearly lower in the picture and looks smaller.
  largest = max(track.size for track, _, elevation in heads if elevation > .6 * highest)
  near = [(t, b, e) for t, b, e in heads if e > .34 * highest and t.size > .4 * largest]
  distance = min(max((LIGHT_HEIGHT - CAMERA_HEIGHT) / math.tan(highest), MIN_DISTANCE), MAX_DISTANCE)
  return [Light(t.key, t.color, b, distance, CAMERA_HEIGHT + distance * math.tan(e)) for t, b, e in sorted(near, key=lambda h: -h[2])[:6]]
