"""Watches the road camera for traffic lights and vehicle sizes, only while the simplified driving view is selected.

The result is drawn on the screen and used for nothing else. It runs at the lowest priority on the small cores: a color
scan five times a second, and the detector only when a new lamp-colored spot needs a name or a new vehicle needs a size.
"""
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
import time

import numpy as np

from openpilot.cereal import messaging
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.hardware import PC
from openpilot.common.realtime import drop_realtime, set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.starpilot.traffic_lights.detector import INPUT_HEIGHT, INPUT_WIDTH, RoadDetector, crop_for
from openpilot.starpilot.traffic_lights.geometry import MIN_ELEVATION, Approach, PixelDirections, next_lights
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.starpilot.traffic_lights.sizes import VehicleSizes
from openpilot.starpilot.traffic_lights.spots import find_spots
from openpilot.starpilot.traffic_lights.status import RoadStatus, status_path, write_status
from openpilot.starpilot.traffic_lights.tracker import SpotTracker

try:
  import cv2
except ImportError:
  cv2 = None

CORES = (2, 3)  # not the screen's core
SCAN_S = .2
REST = 1.5  # after each detector look, rest this many times as long as it took
MIN_REST_S = .4
VEHICLE_SCALE = 2.6  # full-frame pixels per detector pixel when measuring vehicles
VEHICLE_LOOK_S, VEHICLE_IDLE_S = 2.5, 10.0  # between vehicle looks while something needs a size, and otherwise
MAX_MODEL_DROP = 1.0  # percent; stand aside if the driving model is not keeping up


def detector_scale(size: float) -> float:
  """Full-frame pixels per detector pixel, so a housing around a lamp of this size is easy to recognize."""
  return min(3.0, max(1.0, 3.5 * size / 45))


class RoadFinder:
  """Everything except the camera and the process: give it frames and radar points, get lights and vehicle sizes."""
  def __init__(self, detector, run_later):
    self.detector, self.run_later = detector, run_later
    self.tracker, self.approach, self.sizes = SpotTracker(), Approach(), VehicleSizes()
    self.looking: Future | None = None
    self.finish = None
    self.rest_until = self.vehicles_at = -math.inf
    self.measuring = False
    self.last: float | None = None

  @staticmethod
  def _inspect(detect, image: np.ndarray, x: int, y: int):
    """Runs on the worker: detect, then move the corners back to full-frame pixels."""
    started = time.monotonic()
    sx, sy = image.shape[1] / INPUT_WIDTH, image.shape[0] / INPUT_HEIGHT
    found = detect(cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA))
    return [(first, x + x1 * sx, y + y1 * sy, x + x2 * sx, y + y2 * sy) for first, x1, y1, x2, y2 in found], time.monotonic() - started

  def _look(self, detect, finish, luma, chroma, x: int, y: int, w: int, h: int) -> None:
    image = cv2.cvtColorTwoPlane(np.ascontiguousarray(luma[y:y + h, x:x + w]), np.ascontiguousarray(chroma[y // 2:(y + h) // 2, x // 2:(x + w) // 2]),
                                 cv2.COLOR_YUV2BGR_NV12)
    self.finish = finish
    self.looking = self.run_later(self._inspect, detect, image, x, y)

  def update(self, luma: np.ndarray, chroma: np.ndarray, directions: PixelDirections, v_ego: float, now: float, may_look: bool = True,
             points: list[tuple[int, float, float]] | None = None) -> RoadStatus:
    """points: (radar track, x ahead of the camera, y right), or None without a radar reading."""
    height, width = luma.shape
    dt = min(1.0, max(0.0, now - self.last)) if self.last is not None else 0.0
    self.last = now
    if self.looking is not None and self.looking.done():
      boxes, took = self.looking.result()
      self.finish(boxes, now)
      # Lights come first: after measuring vehicles, a new lamp does not wait for the full rest.
      self.looking, self.rest_until = None, now + (MIN_REST_S if self.measuring else max(MIN_REST_S, REST * took))
    points = points or []
    self.sizes.refresh(points, now)
    spots = find_spots(cv2, luma, chroma, 0, int(directions.row(MIN_ELEVATION)))
    self.tracker.update(spots, now, stopped=v_ego < .3)
    if self.looking is None and may_look and now >= self.rest_until:
      if waiting := self.tracker.to_check(now):
        self.measuring = False
        scale = detector_scale(waiting[0].size)
        w, h = min(width, int(INPUT_WIDTH * scale)) & ~1, min(height, int(INPUT_HEIGHT * scale)) & ~1
        x, y = crop_for(waiting, width, height, scale)
        self._look(self.detector.boxes, lambda boxes, _: self.tracker.apply(boxes, now, (x, y, x + w, y + h)), luma, chroma, x, y, w, h)
      elif points and not self.tracker.fresh(now) and now - self.vehicles_at > (VEHICLE_LOOK_S if self.sizes.wanted(points) else VEHICLE_IDLE_S):
        self.vehicles_at, self.measuring = now, True
        w, h = min(width, int(INPUT_WIDTH * VEHICLE_SCALE)) & ~1, min(height, int(INPUT_HEIGHT * VEHICLE_SCALE)) & ~1
        x, y = (width - w) // 2 & ~1, int(min(max(directions.row(0.0) - .52 * h, 0), height - h)) & ~1
        self._look(self.detector.vehicles, lambda boxes, later: self.sizes.observe(boxes, points, directions, (x, y, x + w, y + h), later),
                   luma, chroma, x, y, w, h)
    return RoadStatus(self.approach.update(next_lights(self.tracker.lights(), directions), v_ego, dt, now), self.sizes.shapes())


def _frame(client):
  """Borrowed views of the newest picture. They are only valid until the next receive."""
  buffer = client.recv(100)
  if buffer is None:
    return None
  stride, width, height, uv_offset = int(client.stride), int(client.width), int(client.height), int(client.uv_offset)
  raw = np.frombuffer(buffer.data, dtype=np.uint8)
  if not 0 < width <= stride or height <= 0 or width % 2 or height % 2 or uv_offset < stride * height or raw.size < uv_offset + stride * (height // 2):
    return None
  luma = raw[:stride * height].reshape(height, stride)[:, :width]
  chroma = raw[uv_offset:uv_offset + stride * (height // 2)].reshape(height // 2, stride)[:, :width].reshape(height // 2, width // 2, 2)
  return luma, chroma


def _configure() -> None:
  if PC:
    return
  for step in (drop_realtime, lambda: set_core_affinity(list(CORES)), lambda: os.nice(19)):
    try:
      step()
    except OSError:
      pass


def main() -> None:
  from msgq.visionipc import VisionIpcClient

  if cv2 is None:
    cloudlog.error("traffic light finder needs OpenCV")
    while True:
      time.sleep(60)
  _configure()
  cv2.setNumThreads(1)
  path = status_path()
  sm = messaging.SubMaster(["carState", "extrinsicsCalibration", "deviceState", "narrowRoadCameraState", "drivingModelData", "radarTracks"])
  client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  with ThreadPoolExecutor(max_workers=1) as pool:
    finder = RoadFinder(RoadDetector(cv2), pool.submit)
    directions, calibration = None, None
    while True:
      started = time.monotonic()
      sm.update(0)
      if not client.is_connected() and not client.connect(False):
        time.sleep(1.0)
        continue
      if sm.seen["extrinsicsCalibration"] and sm.valid["extrinsicsCalibration"] and sm.seen["deviceState"] and sm.seen["narrowRoadCameraState"]:
        rpy = tuple(sm["extrinsicsCalibration"].rpyCalib)
        if len(rpy) == 3 and rpy != calibration:
          camera = DEVICE_CAMERAS[(str(sm["deviceState"].deviceType), str(sm["narrowRoadCameraState"].sensor))].narrow_road
          directions, calibration = PixelDirections(camera.focal_length, (camera.width / 2, camera.height / 2), rpy), rpy
      frame = _frame(client) if directions is not None else None
      if frame is not None:
        v_ego = float(sm["carState"].vEgo) if sm.valid["carState"] and math.isfinite(sm["carState"].vEgo) else 0.0
        may_look = sm.valid["drivingModelData"] and sm["drivingModelData"].frameDropPerc < MAX_MODEL_DROP
        radar = sm["radarTracks"].points if sm.valid["radarTracks"] and sm.alive["radarTracks"] else ()
        points = [(int(p.trackId), float(p.dRel) + RADAR_TO_CAMERA, -float(p.yRel)) for p in radar]
        write_status(path, time.monotonic_ns(), finder.update(*frame, directions, v_ego, started, may_look, points))
      time.sleep(max(.02, SCAN_S - (time.monotonic() - started)))


if __name__ == "__main__":
  main()
