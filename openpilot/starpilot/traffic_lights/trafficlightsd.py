"""Watches the road camera for traffic lights, only while the simplified driving view is selected.

The result is drawn on the screen and used for nothing else. It runs at the lowest priority on the small cores: a color
scan five times a second, and the detector only when a new lamp-colored spot needs a name.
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
from openpilot.starpilot.traffic_lights.detector import INPUT_HEIGHT, INPUT_WIDTH, LightDetector, crop_for
from openpilot.starpilot.traffic_lights.geometry import MIN_ELEVATION, Approach, PixelDirections, next_lights
from openpilot.starpilot.traffic_lights.spots import find_spots
from openpilot.starpilot.traffic_lights.status import status_path, write_lights
from openpilot.starpilot.traffic_lights.tracker import SpotTracker

try:
  import cv2
except ImportError:
  cv2 = None

CORES = (2, 3)  # not the screen's core
SCAN_S = .2
REST = 1.5  # after each detector look, rest this many times as long as it took
MIN_REST_S = .4
MAX_MODEL_DROP = 1.0  # percent; stand aside if the driving model is not keeping up


def detector_scale(size: float) -> float:
  """Full-frame pixels per detector pixel, so a housing around a lamp of this size is easy to recognize."""
  return min(3.0, max(1.0, 3.5 * size / 45))


class LightFinder:
  """Everything except the camera and the process: give it frames, get lights."""
  def __init__(self, detector, run_later):
    self.detector, self.run_later = detector, run_later
    self.tracker, self.approach = SpotTracker(), Approach()
    self.looking: Future | None = None
    self.look: tuple[float, tuple[float, float, float, float]] = (0.0, (0.0, 0.0, 0.0, 0.0))
    self.rest_until = -math.inf
    self.last: float | None = None

  def _inspect(self, image: np.ndarray, x: int, y: int, sx: float, sy: float):
    started = time.monotonic()
    image = cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)
    boxes = [(score, x + x1 * sx, y + y1 * sy, x + x2 * sx, y + y2 * sy) for score, x1, y1, x2, y2 in self.detector.boxes(image)]
    return boxes, time.monotonic() - started

  def update(self, luma: np.ndarray, chroma: np.ndarray, directions: PixelDirections, v_ego: float, now: float, may_look: bool = True):
    height, width = luma.shape
    dt = min(1.0, max(0.0, now - self.last)) if self.last is not None else 0.0
    self.last = now
    if self.looking is not None and self.looking.done():
      (boxes, took), self.looking = self.looking.result(), None
      self.tracker.apply(boxes, *self.look)
      self.rest_until = now + max(MIN_REST_S, REST * took)
    spots = find_spots(cv2, luma, chroma, 0, int(directions.row(MIN_ELEVATION)))
    self.tracker.update(spots, now, stopped=v_ego < .3)
    if self.looking is None and may_look and now >= self.rest_until and (waiting := self.tracker.to_check(now)):
      scale = detector_scale(waiting[0].size)
      w, h = min(width, int(INPUT_WIDTH * scale)) & ~1, min(height, int(INPUT_HEIGHT * scale)) & ~1
      x, y = crop_for(waiting, width, height, scale)
      image = cv2.cvtColorTwoPlane(np.ascontiguousarray(luma[y:y + h, x:x + w]), np.ascontiguousarray(chroma[y // 2:(y + h) // 2, x // 2:(x + w) // 2]),
                                   cv2.COLOR_YUV2BGR_NV12)
      self.look = (now, (x, y, x + w, y + h))
      self.looking = self.run_later(self._inspect, image, x, y, w / INPUT_WIDTH, h / INPUT_HEIGHT)
    return self.approach.update(next_lights(self.tracker.lights(), directions), v_ego, dt, now)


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
  sm = messaging.SubMaster(["carState", "extrinsicsCalibration", "deviceState", "narrowRoadCameraState", "drivingModelData"])
  client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_NARROW_ROAD, True)
  with ThreadPoolExecutor(max_workers=1) as pool:
    finder = LightFinder(LightDetector(cv2), pool.submit)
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
        lights = finder.update(*frame, directions, v_ego, started, may_look)
        write_lights(path, time.monotonic_ns(), lights)
      time.sleep(max(.02, SCAN_S - (time.monotonic() - started)))


if __name__ == "__main__":
  main()
