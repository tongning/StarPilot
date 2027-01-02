"""A simplified driving view drawn instead of the camera picture, with a light and a dark version.

It shows only what the comma knows: the road and path from the driving model and the vehicles ahead from the radar and
camera. Nothing senses the space beside and behind the car, so that space is fogged and never drawn as empty road.
"""
from functools import lru_cache
import math
import time

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.ui.ui_state import UIStatus, ui_state
from openpilot.starpilot.ui.path_markers import PathMarkerInput, StopPoint
from openpilot.starpilot.ui.raylib import draw_triangle_strip, rl
from openpilot.starpilot.traffic_lights.geometry import PixelDirections
from openpilot.starpilot.traffic_lights.spots import GREEN, RED, YELLOW
from openpilot.starpilot.traffic_lights.status import RoadStatus, read_status, status_path
from openpilot.starpilot.ui.simplified_scene import (Pace, Signals, SignMarker, StopNotice, StopNotices, Theme, VEHICLE_LENGTH,
                                                     Vehicle, VehicleTracker, light_ahead)
from openpilot.starpilot.speed_limits.vision.stop_observation import ROAD_FOCAL_PX, STOP_SIGN_HEIGHT_M
from openpilot.system.ui.lib.application import FONT_SCALE, FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

MODEL_MAX_AGE_NS = 500_000_000
RADAR_MAX_AGE_NS = 300_000_000
SIGN_MAX_AGE_NS = 1_500_000_000
CLEAR_SIGN = .82
DRAW_DISTANCE = 110.0  # m
ROAD_START = -10.0  # m, below the lower edge of the view

# Seen from far behind through a long lens, so distant vehicles stay large on the small screen while lanes and vehicles keep
# their true proportions. Lengths are in meters, FOCAL and CENTER_Y in screen heights.
EYE_BACK, EYE_UP, EYE_PITCH = 26.0, 7.4, math.radians(11.6)
FOCAL, CENTER_Y = 2.8, .53
# The distance ahead is squeezed so the whole road fits. Nearby distances are true.
SQUEEZE = 42.0  # m, the drawn length of an endless road
FLATTEN = .5  # vehicles are low slabs, so the road and the traffic behind them stay visible
TALL, TALL_LENGTH = 2.5, 9.0  # m, trucks and buses are longer than they look from behind
FAR_ROW = CENTER_Y + FOCAL * math.tan(math.atan(EYE_UP / (EYE_BACK + SQUEEZE)) - EYE_PITCH)  # where the squeezed road ends, in screen heights

EGO_CENTER = -1.0  # m, the middle of this car relative to its camera
EGO_FRONT = 1.6
PATH_HALF_WIDTH = .85
LANE_HALF_WIDTH = 1.8
LINE_HALF_WIDTH = .07
EDGE_STD_MAX = 1.2  # m, hide road edges the model is unsure of
LINE_PROB_MIN = .15
SEEN_FROM, SEEN_FULL = 1.0, 11.0  # m ahead of the camera over which the radar comes to cover the next lanes
PATH_BANDS = 12
TICK_SPACING = 14.0  # m between the faint marks that show speed

# (light, dark)
COLORS = {
  "sky": ((224, 229, 236), (19, 22, 28)),
  # White speed and icons sit on these two, so the light version keeps them deep enough to read.
  "zenith": ((84, 100, 126), (6, 7, 10)),
  "unknown": ((98, 112, 134), (6, 7, 9)),
  "ground": ((206, 211, 217), (17, 19, 24)),
  "road": ((243, 245, 247), (33, 36, 42)),
  "tick": ((234, 237, 240), (39, 42, 49)),
  "line": ((134, 141, 150), (150, 158, 170)),
  "edge": ((160, 166, 174), (92, 99, 110)),
  "path": ((36, 104, 246), (52, 122, 255)),
  "idle": ((172, 178, 187), (84, 91, 102)),
  "car": ((96, 142, 208), (40, 84, 160)),
  "lead": ((44, 104, 204), (84, 144, 236)),
  "glass": ((52, 58, 68), (28, 32, 39)),
  "ego": ((226, 231, 239), (214, 220, 230)),
  "shadow": ((60, 68, 80), (0, 0, 0)),
  "stop": ((222, 40, 52), (240, 62, 70)),
  "plan": ((214, 128, 10), (255, 176, 46)),
  "pole": ((98, 106, 118), (104, 112, 124)),
  "housing": ((30, 33, 39), (38, 42, 49)),
  "unlit": ((62, 66, 74), (66, 71, 80)),
  "blind": ((219, 41, 56), (219, 41, 56)),
}
# Path color by what the plan wants, from strong slowing to strong speeding up. The middle is the normal blue.
PACE_COLORS = ((-1.0, (238, 52, 48)), (-.55, (255, 140, 30)), (-.16, (255, 204, 66)), (-.10, None), (0.0, None), (.55, (30, 200, 110)), (1.0, (22, 224, 92)))
PACE_STEPS = 24
LIGHT_COLORS = {RED: (255, 48, 52), YELLOW: (255, 190, 32), GREEN: (36, 226, 124)}
LAMP_ON, LAMP_OFF = (255, 34, 34), (128, 30, 34)


def _car_mesh():
  """A plain sedan: corner points, then faces as (corner indexes, brightness, material)."""
  points: list[tuple[float, float, float]] = []
  faces: list[tuple[tuple[int, int, int, int], float, str]] = []

  def loft(sections, roof, side, cap, material):
    """sections: (x, half width, bottom, top), rear to front."""
    base = len(points)
    for x, half, low, high in sections:
      points.extend(((x, -half, low), (x, half, low), (x, half, high), (x, -half, high)))
    for i in range(len(sections) - 1):
      a, b = base + 4 * i, base + 4 * (i + 1)
      faces.append(((a + 3, a + 2, b + 2, b + 3), roof[i], material[0][i]))
      faces.append(((a, a + 3, b + 3, b), side, material[1]))
      faces.append(((a + 1, b + 1, b + 2, a + 2), side, material[1]))
    faces.append(((base, base + 1, base + 2, base + 3), cap, material[2]))

  loft(((-2.38, .80, .32, .84), (-2.25, .90, .24, .98), (-1.2, .925, .2, 1.0), (1.0, .925, .2, .96), (2.0, .88, .22, .80), (2.35, .74, .3, .62)),
       (1.0, 1.06, 1.0, 1.0, .95), .74, .80, (("paint",) * 5, "paint", "paint"))
  loft(((-1.85, .74, .99, 1.0), (-.95, .60, 1.0, 1.40), (.10, .60, 1.0, 1.43), (1.15, .74, .95, .97)),
       (1.0, 1.16, 1.0), .9, .9, (("glass", "paint", "glass"), "glass", "paint"))
  for side in (-1, 1):
    base = len(points)
    inner, outer = (.46, .84) if side > 0 else (-.84, -.46)
    points.extend(((-2.39, inner, .66), (-2.39, outer, .66), (-2.39, outer, .80), (-2.39, inner, .80)))
    faces.append(((base, base + 1, base + 2, base + 3), 1.0, "lamp"))
  return np.array(points, dtype=np.float32), faces


def _block_mesh():
  """A plain block with rounded corners and a soft upper edge, one unit long, wide and high. The type of a vehicle is unknown."""
  def ring(inset: float, z: float):
    x, y, cut = .5 - inset * .5, .5 - inset, .2
    return [(-x, -y + cut, z), (-x, y - cut, z), (-x + cut / 2, y, z), (x - cut / 2, y, z),
            (x, y - cut, z), (x, -y + cut, z), (x - cut / 2, -y, z), (-x + cut / 2, -y, z)]

  points = [*ring(0.0, .1), *ring(0.0, .8), *ring(.06, 1.0)]
  rear, side, front = .74, .6, .64
  shades = (rear, .67, side, front, front, front, side, .67)
  faces: list[tuple[tuple[int, int, int, int], float, str]] = []
  for i in range(8):
    j = (i + 1) % 8
    faces.append(((i, j, 8 + j, 8 + i), shades[i], "paint"))
    faces.append(((8 + i, 8 + j, 16 + j, 16 + i), 1.28, "edge"))
  faces += [((16, 17, 18, 23), 1.1, "paint"), ((23, 18, 19, 22), 1.1, "paint"), ((22, 19, 20, 21), 1.1, "paint")]
  return np.array(points, dtype=np.float32), faces


class Mesh:
  """Corner points with two shadow strips appended, and faces as triangle strips."""
  def __init__(self, points: np.ndarray, faces, length: float, width: float):
    shadow = [(x * length * grow, y * width * grow, 0.0) for grow in (1.10, 1.0) for x, y in ((1, -1), (-1, -1), (1, 1), (-1, 1))]
    self.points = np.concatenate((points, np.array(shadow, dtype=np.float32)))
    self.shadow = len(points)
    self.faces = faces
    self.strips = np.array([face[0] for face in faces])[:, [0, 1, 3, 2]]


SEDAN = Mesh(*_car_mesh(), 2.55, 1.06)
BLOCK = Mesh(*_block_mesh(), .53, .56)
DETAIL_DISTANCE = 60.0  # m, farther blocks go without the soft edge


SIGNALS_BETWEEN = (.265, .77)  # shares of the view's width
LAMP_ROWS = ((-.6, RED), (0.0, YELLOW), (.6, GREEN))
FOG_X = np.concatenate(([ROAD_START, -4.0, -2.0], np.linspace(SEEN_FROM - 1.5, SEEN_FULL, 24))).astype(np.float32)
FOG_ALPHA = [float(t * t * (3 - 2 * t)) for t in np.clip((SEEN_FULL - (FOG_X[:-1] + FOG_X[1:]) / 2) / (SEEN_FULL + 2.0), 0.0, 1.0)]


def squeeze(x):
  """How far ahead the view draws something x meters ahead."""
  return np.where(x > 0, SQUEEZE * (1.0 - np.exp(-np.maximum(x, 0.0) / SQUEEZE)), x).astype(np.float32)


class View:
  """Flat-road projection from car coordinates to the screen."""
  def __init__(self, rect: rl.Rectangle):
    self.x, self.y, self.width, self.height = rect.x, rect.y, rect.width, rect.height
    self.focal = FOCAL * rect.height
    self.cx, self.cy = rect.x + rect.width / 2, rect.y + CENTER_Y * rect.height
    self.cos, self.sin = math.cos(EYE_PITCH), math.sin(EYE_PITCH)

  def points(self, x: np.ndarray, y, z=0.0) -> np.ndarray:
    """Screen points of road positions, with the distance squeezed."""
    return self.project(squeeze(x), y, z)[0]

  def ground(self, x: float, y: float) -> tuple[float, float, float]:
    """Screen position of one road point and the size of a meter there."""
    screen, depth = self.project(squeeze(np.array([x], dtype=np.float32)), y)
    return float(screen[0, 0]), float(screen[0, 1]), self.focal / max(float(depth[0]), .1)

  def project(self, x: np.ndarray, y, z=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Screen points and depth of already squeezed positions. Depth at or below zero is behind the viewpoint."""
    ahead, up = x + EYE_BACK, z - EYE_UP
    depth = ahead * self.cos - up * self.sin
    scale = self.focal / np.maximum(depth, .1)
    screen = np.empty((len(x), 2), dtype=np.float32)
    screen[:, 0] = self.cx + y * scale
    screen[:, 1] = self.cy - (ahead * self.sin + up * self.cos) * scale
    return screen, depth


@lru_cache(maxsize=2048)
def _color(name: str, dark: int, alpha: int, shade: float) -> rl.Color:
  light, night = COLORS[name]
  return rl.Color(*(int(min(255, max(0, (a + (b - a) * dark / 50) * shade))) for a, b in zip(light, night, strict=True)), alpha)


def mix(name: str, dark: float, alpha: float = 1.0, shade: float = 1.0) -> rl.Color:
  # Rounded so a frame reuses a few hundred colors instead of building each one again.
  return _color(name, round(dark * 50), 5 * round(51 * min(1.0, max(0.0, alpha))), shade)


@lru_cache(maxsize=2048)
def _path_color(pace: int, dark: int, alpha: int) -> rl.Color:
  steady = tuple(a + (b - a) * dark / 50 for a, b in zip(*COLORS["path"], strict=True))
  stops = [(at, color or steady) for at, color in PACE_COLORS]
  return rl.Color(*(int(np.interp(pace / PACE_STEPS, [at for at, _ in stops], [color[i] for _, color in stops])) for i in range(3)), alpha)


@lru_cache(maxsize=256)
def _lamp(on: bool, alpha: int) -> rl.Color:
  return rl.Color(*(LAMP_ON if on else LAMP_OFF), alpha)


def convex(points: np.ndarray, color: rl.Color) -> None:
  """Fill a small convex polygon whichever way it is wound."""
  if color.a == 0 or len(points) < 3:
    return
  nxt = np.roll(points, -1, axis=0)
  if float(np.sum(points[:, 0] * nxt[:, 1] - nxt[:, 0] * points[:, 1])) > 0:  # raylib culls this winding
    points = points[::-1]
  order, low, high = [0], 1, len(points) - 1
  while low <= high:
    order.append(low)
    if high > low:
      order.append(high)
    low, high = low + 1, high - 1
  draw_triangle_strip(np.ascontiguousarray(points[order], dtype=np.float32), len(points), color)


def ribbon(left: np.ndarray, right: np.ndarray, color: rl.Color) -> None:
  """Fill between two screen curves that run away from the car."""
  if color.a == 0 or len(left) < 2:
    return
  strip = np.empty((2 * len(left), 2), dtype=np.float32)
  strip[0::2], strip[1::2] = left, right
  draw_triangle_strip(strip, len(strip), color)


class Line:
  """One model polyline, sampled at the distances the view draws."""
  GRID = np.concatenate((np.arange(ROAD_START, 12., 1.), np.arange(12., 40., 2.), np.arange(40., DRAW_DISTANCE + 1, 5.))).astype(np.float32)

  def __init__(self, line):
    x, y = np.array(line.x, dtype=np.float32), np.array(line.y, dtype=np.float32)
    self.valid = len(x) > 1 and len(x) == len(y) and bool(np.isfinite(x).all() and np.isfinite(y).all())
    if self.valid:
      self.y = np.interp(self.GRID, x, y).astype(np.float32)
      self.end = float(x[-1])

  def at(self, x: float) -> float:
    return float(np.interp(x, self.GRID, self.y))


class Scene:
  """The parts of one modelV2 message the view uses, copied so drawing never depends on a later message."""
  def __init__(self, model):
    self.path = Line(model.position)
    self.lines = [Line(line) for line in model.laneLines][:4]
    self.probs = list(model.laneLineProbs)[:4]
    self.edges = [Line(line) for line in model.roadEdges][:2]
    self.edge_stds = list(model.roadEdgeStds)[:2]
    self.valid = self.path.valid

  def edge(self, side: int) -> Line | None:
    return self.edges[side] if side < len(self.edges) and self.edges[side].valid and self.edge_stds[side] < EDGE_STD_MAX else None

  def line(self, index: int) -> Line | None:
    return self.lines[index] if index < len(self.lines) and self.lines[index].valid and self.probs[index] > LINE_PROB_MIN else None


class SimplifiedRoad:
  def __init__(self, tracks_source=None, clock=time.monotonic, status_source=None):
    self._tracks_source, self._clock = tracks_source, clock
    self._status_path = status_path()
    self._status_source = status_source or (lambda now_ns: read_status(self._status_path, now_ns))
    self.signals, self.sign, self.pace = Signals(), SignMarker(), Pace()
    self._directions: tuple | None = None
    self.tracker, self.theme, self.notices = VehicleTracker(), Theme(), StopNotices()
    self.stop_point = StopPoint()
    self.scene: Scene | None = None
    self._model_frame = self._drive_frame = -1
    self._last: float | None = None
    self._traveled = 0.0
    self._active = FirstOrderFilter(0.0, .2, 1 / gui_app.target_fps)
    self._notice: StopNotice | None = None
    self._notice_alpha = 0.0

  # ---- inputs ----

  def _radar(self, now_ns: int):
    """The newest radar points, or None when there is no new message. The socket opens only while this view is used."""
    if self._tracks_source is None:
      socket = messaging.sub_sock("radarTracks", conflate=True)
      self._tracks_source = lambda: messaging.recv_one_or_none(socket)
    event = self._tracks_source()
    if event is None or not event.valid or not 0 <= now_ns - event.logMonoTime < RADAR_MAX_AGE_NS:
      return None
    return [(point.trackId, point.dRel, point.yRel, point.vRel) for point in event.radarTracks.points]

  @staticmethod
  def _fresh(sm, service: str, now_ns: int, max_age_ns: int = MODEL_MAX_AGE_NS):
    if not sm.seen[service] or not sm.valid[service] or sm.recv_frame[service] < ui_state.started_frame:
      return None
    return sm[service] if 0 <= now_ns - sm.logMonoTime[service] < max_age_ns else None

  def _episode(self, sm, now_ns: int) -> int:
    plan, companion = self._fresh(sm, "longitudinalPlan", now_ns), self._fresh(sm, "starpilotLongitudinalPlan", now_ns)
    drive = int(sm["deviceState"].startedMonoTime)
    if (plan is None or companion is None or companion.version != 1 or
        not 0 < drive == companion.driveStartMonoTime < companion.forceStopEpisodeMonoTime <= companion.sourcePlanMonoTime):
      return 0
    return int(companion.forceStopEpisodeMonoTime)

  def _update(self, markers: PathMarkerInput | None, now_ns: int) -> tuple[list[Vehicle], float]:
    sm, now = ui_state.sm, self._clock()
    dt = min(max(now - self._last, 0.0), .25) if self._last is not None else 0.0
    self._last = now
    if self._drive_frame != ui_state.started_frame:
      self._drive_frame, self._model_frame, self.scene = ui_state.started_frame, -1, None
      self.tracker.reset()
      self.theme.reset()
      self.notices.reset()
      self.stop_point = StopPoint()
      self._notice, self._notice_alpha = None, 0.0
      self.signals.reset()
      self.sign.reset()
      self.pace.reset()
    car = self._fresh(sm, "carState", now_ns)
    v_ego = max(0.0, float(car.vEgo)) if car is not None and math.isfinite(car.vEgo) else 0.0
    self._traveled = (self._traveled + v_ego * dt) % (TICK_SPACING * 2)

    model = self._fresh(sm, "modelV2", now_ns)
    new_model = model is not None and sm.recv_frame["modelV2"] != self._model_frame
    if model is None:
      self.scene = None
    elif new_model:
      self._model_frame, self.scene = sm.recv_frame["modelV2"], Scene(model)

    lead = None
    if model is not None and len(model.leadsV3):
      first = model.leadsV3[0]  # the later entries are this car's future, not other cars
      if len(first.x) and len(first.y) and len(first.v):
        lead = (float(first.x[0]), float(first.y[0]), float(first.v[0]), float(first.prob))
    points = self._radar(now_ns)
    if points is not None or new_model and lead is not None and not self.tracker.tracks:
      self.tracker.observe(points or [], lead, v_ego, now)
    status = self._status_source(now_ns) or RoadStatus()
    self.tracker.reshape(status.shapes, dt)
    vehicles = self.tracker.step(v_ego, dt, now)
    for vehicle in vehicles:
      vehicle.lead = False
    followed = [v for v in vehicles if self.scene is not None and self.scene.valid and v.alpha > .5 and abs(v.y - self.scene.path.at(v.x)) < 1.5]
    if followed:
      followed[-1].lead = True

    control = self._fresh(sm, "carControl", now_ns)
    long_active = control is not None and control.longActive
    lateral = markers is not None and markers.lateral_active or control is not None and control.latActive
    self._active.update(float(lateral or long_active or ui_state.status == UIStatus.ENGAGED))

    speed_plan = self._fresh(sm, "longitudinalPlan", now_ns)
    self.pace.update(float(speed_plan.aTarget) if speed_plan is not None and long_active and v_ego > .1 else None, dt)

    planned = path_end = None
    if model is not None and self.scene is not None and self.scene.valid:
      visible = self.stop_point.update(model, new_model, v_ego, [v.x for v in followed])
      following = speed_plan is not None and str(speed_plan.longitudinalPlanSource).startswith("lead")
      planned = self.stop_point.d if visible and not following else None
      path_end = self.scene.path.end
    sign_ns = markers.stop_sign_ns if markers is not None else 0
    sign_seen = 0 < sign_ns <= now_ns and now_ns - sign_ns < SIGN_MAX_AGE_NS or self._clear_sign(sm, now_ns)
    path = self.scene.path if self.scene is not None and self.scene.valid else None
    self.signals.update(status.lights, path.at if path is not None else None, dt)
    self.sign.update(self._sign_position(sm) if sign_seen else None, v_ego, dt, now)
    notice = self.notices.update(v_ego=v_ego, dt=dt, now=now, sign_seen=sign_seen,
                                 episode=self._episode(sm, now_ns), path_end=path_end, planned=planned,
                                 active=long_active and v_ego > .3)
    if notice is not None:
      self._notice, self._notice_alpha = notice, min(1.0, self._notice_alpha + dt / .15)
    else:
      self._notice_alpha = max(0.0, self._notice_alpha - dt / .3)
      if self._notice_alpha == 0:
        self._notice = None

    braking = car is not None and (car.brakePressed or long_active and control.actuators.accel < -.3)
    return vehicles, self.theme.update(ui_state.light_sensor, now, dt), braking

  @staticmethod
  def _clear_sign(sm, now_ns: int) -> bool:
    """One very clear look is enough to draw a stop sign. Stopping for it still needs the planner's own confirmation."""
    try:
      sample = sm["slcVisionObservation"].vision.stopSigns
      return bool(sm.seen["slcVisionObservation"] and sm.recv_frame["slcVisionObservation"] >= ui_state.started_frame and
                  0 < sample.observedMonoTime <= now_ns and now_ns - sample.observedMonoTime < SIGN_MAX_AGE_NS and
                  any(item.confidence >= CLEAR_SIGN for item in sample.detections))
    except (AttributeError, KeyError, TypeError, ValueError):
      return False

  def _sign_position(self, sm) -> tuple[float, float] | None:
    """Where the camera's clearest stop sign stands, as (ahead, right) in meters."""
    try:
      stops, calibration = sm["slcVisionObservation"].vision, tuple(sm["extrinsicsCalibration"].rpyCalib)
      sample = stops.stopSigns
      if str(stops.stream) != "road" or not len(sample.detections) or len(calibration) != 3:
        return None
      size = (int(sample.imageWidth), int(sample.imageHeight))
      if self._directions is None or self._directions[0] != (size, calibration):
        self._directions = (size, calibration), PixelDirections(ROAD_FOCAL_PX[size], (size[0] / 2, size[1] / 2), calibration)
      box = max(sample.detections, key=lambda item: item.confidence)
      height = box.y2Pixels - box.y1Pixels
      if height <= 0:
        return None
      bearing, _ = self._directions[1].direction((box.x1Pixels + box.x2Pixels) / 2, (box.y1Pixels + box.y2Pixels) / 2)
      distance = ROAD_FOCAL_PX[size] * STOP_SIGN_HEIGHT_M / height
      return distance * math.cos(bearing), distance * math.sin(bearing)
    except (AttributeError, KeyError, TypeError, ValueError):
      return None

  # ---- drawing ----

  def render(self, rect: rl.Rectangle, markers: PathMarkerInput | None = None, *, blind_sides: tuple[bool, bool] = (False, False)) -> None:
    vehicles, dark, braking = self._update(markers, ui_state.display_time_ns())
    view = View(rect)
    rl.draw_rectangle_rec(rect, mix("ground", dark))
    scene = self.scene if self.scene is not None and self.scene.valid else None
    if scene is not None:
      self._draw_road(view, scene, dark)
      self._draw_path(view, scene, vehicles, dark)
    self._draw_unknown(view, scene, dark, blind_sides)
    # Distance fades into the sky, which also hides the far end of every line.
    left, top, width, height = int(rect.x), int(rect.y), int(rect.width), int(rect.height)
    fade_top = int(rect.y + FAR_ROW * rect.height)
    rl.draw_rectangle_gradient_v(left, top, width, fade_top - top, mix("zenith", dark), mix("sky", dark))
    rl.draw_rectangle_gradient_v(left, fade_top, width, int(.10 * height), mix("sky", dark), mix("sky", dark, 0.0))
    # Corners hold the speed, limit and status icons.
    corner, clear = mix("zenith", dark, .8), mix("zenith", dark, 0.0)
    wide, tall = .30 * width, .36 * height
    rl.draw_rectangle_gradient_ex(rl.Rectangle(left, top, wide, tall), corner, clear, clear, clear)
    rl.draw_rectangle_gradient_ex(rl.Rectangle(left + width - wide, top, wide, tall), clear, clear, clear, corner)
    low = int(.17 * height)
    rl.draw_rectangle_gradient_v(left, top + height - low, width, low, mix("unknown", dark, 0.0), mix("unknown", dark, .85))
    if scene is not None and self._notice is not None:
      self._draw_stop_line(view, scene, self._notice, dark)
    self._draw_signals(view, dark)
    self._draw_sign(view, scene, dark)
    blocks = []
    for vehicle in vehicles:
      heading = 0.0
      if scene is not None:
        back, front = vehicle.x, vehicle.x + 2 * VEHICLE_LENGTH
        drift = vehicle.y - scene.path.at(back)  # follow the lane the vehicle is in
        heading = math.atan2(scene.path.at(front) + drift - vehicle.y, float(squeeze(front) - squeeze(back)))
      far = min(1.0, max(0.0, (DRAW_DISTANCE + 10 - vehicle.x) / 30))
      blocks.append((vehicle.x, vehicle.y, heading, "lead" if vehicle.lead else "car", vehicle.alpha * far, vehicle.width, vehicle.height))
    self._draw_blocks(view, blocks, dark)
    self._draw_own_car(view, dark, braking)
    if scene is not None and self._notice is not None:
      self._draw_notice(view, self._notice, dark)

  @staticmethod
  def _ribbons(view: View, items: list[tuple[np.ndarray, np.ndarray, np.ndarray, rl.Color]]) -> None:
    """Draw (x, left y, right y, color) ribbons, projecting all of their points together."""
    if not items:
      return
    screen = view.points(np.concatenate([x for x, _, _, _ in items for _ in range(2)]), np.concatenate([y for _, l, r, _ in items for y in (l, r)]))
    start = 0
    for x, _, _, color in items:
      count = len(x)
      ribbon(screen[start:start + count], screen[start + count:start + 2 * count], color)
      start += 2 * count

  def _draw_road(self, view: View, scene: Scene, dark: float) -> None:
    left, right = scene.edge(0), scene.edge(1)
    grid, path = Line.GRID, scene.path.y
    # Without a believable edge, show the lanes that have lines and nothing beyond them.
    bounds = []
    for edge, outer, inner, side in ((left, 0, 1, -1), (right, 3, 2, 1)):
      line = edge or scene.line(outer) or scene.line(inner)
      bounds.append(line.y if line is not None else path + side * LANE_HALF_WIDTH)
    items = [(grid, bounds[0], bounds[1], mix("road", dark))]
    starts = np.arange(-self._traveled % TICK_SPACING - TICK_SPACING, 70.0, TICK_SPACING)
    ticks = np.stack((np.maximum(starts, ROAD_START), np.maximum(starts + TICK_SPACING / 2, ROAD_START + .1)), axis=1).astype(np.float32)
    sides = [np.interp(ticks, grid, side).astype(np.float32) for side in bounds]
    for i, x in enumerate(ticks):
      items.append((x, sides[0][i], sides[1][i], mix("tick", dark, 1.0 - max(0.0, float(x[0])) / 75)))
    for edge in (left, right):
      if edge is not None:
        items.append((grid, edge.y - .09, edge.y + .09, mix("edge", dark)))
    for index in range(4):
      if (line := scene.line(index)) is not None:
        items.append((grid, line.y - LINE_HALF_WIDTH, line.y + LINE_HALF_WIDTH, mix("line", dark, .35 + .65 * min(1.0, scene.probs[index]))))
    self._ribbons(view, items)

  def _draw_path(self, view: View, scene: Scene, vehicles: list[Vehicle], dark: float) -> None:
    end = min(scene.path.end, 90.0)
    for vehicle in vehicles:
      if vehicle.lead:
        end = min(end, vehicle.x - 2.0)
    if self._notice is not None and self._notice.committed:
      end = min(end, self._notice.distance)
    active = self._active.x
    x = np.linspace(EGO_FRONT, max(EGO_FRONT + .5, end), 2 * PATH_BANDS + 1, dtype=np.float32)
    y = np.interp(x, Line.GRID, scene.path.y).astype(np.float32)
    screen = view.points(np.concatenate((x, x)), np.concatenate((y - PATH_HALF_WIDTH, y + PATH_HALF_WIDTH)))
    left, right = screen[:len(x)], screen[len(x):]
    pace, shade = round(PACE_STEPS * self.pace.value), round(50 * dark)
    for idle, alpha in ((True, .45 * (1 - active)), (False, .95 * active)):
      if alpha > .01:
        for i in range(PATH_BANDS):
          strength = alpha * (1.0 - .4 * i / PATH_BANDS)
          color = mix("idle", dark, strength) if idle else _path_color(pace, shade, 5 * round(51 * strength))
          ribbon(left[2 * i:2 * i + 3], right[2 * i:2 * i + 3], color)

  def _draw_unknown(self, view: View, scene: Scene | None, dark: float, blind_sides: tuple[bool, bool]) -> None:
    """Fog the space beside and behind the car, where nothing can see. A reported blind spot is shown in red."""
    curves = []
    for side, occupied in zip((-1, 1), blind_sides, strict=True):
      line = None if scene is None else scene.line(1 if side < 0 else 2)
      near = (np.interp(FOG_X, Line.GRID, line.y) if line is not None else np.full(len(FOG_X), side * LANE_HALF_WIDTH)) + side * LINE_HALF_WIDTH
      far = near + side * (3.4 if occupied else 30.0)
      curves += [far, near] if side < 0 else [near, far]
    count = len(FOG_X)
    screen = view.points(np.tile(FOG_X, 4), np.concatenate(curves).astype(np.float32))
    for base, occupied in zip((0, 2 * count), blind_sides, strict=True):
      name, strength = ("blind", .6) if occupied else ("unknown", .95)
      for i, alpha in enumerate(FOG_ALPHA):
        first = base + i
        ribbon(screen[first:first + 2], screen[first + count:first + count + 2], mix(name, dark, strength * alpha))

  def _draw_blocks(self, view: View, vehicles: list[tuple[float, float, float, str, float, float, float]], dark: float) -> None:
    """vehicles: (rear x, y, heading, color, alpha, width, height), farthest first."""
    vehicles = [vehicle for vehicle in vehicles if vehicle[4] > .01]
    if not vehicles:
      return
    place = np.array([(*v[:3], v[5], v[6]) for v in vehicles], dtype=np.float32)
    width, height = place[:, 3:4], FLATTEN * place[:, 4:5]
    real = np.where(place[:, 4:5] > TALL, TALL_LENGTH, VEHICLE_LENGTH)
    rear = squeeze(place[:, :1])
    length = np.maximum(squeeze(place[:, :1] + real) - rear, .55 * real)
    c, s = np.cos(place[:, 2:3]), np.sin(place[:, 2:3])
    bx, by = BLOCK.points[:, 0] * length, BLOCK.points[:, 1] * width
    x, y = rear + length / 2 + bx * c - by * s, place[:, 1:2] + bx * s + by * c
    self._draw_meshes(view, BLOCK, x, y, BLOCK.points[:, 2] * height, [(v[3], v[4], False, v[0] > DETAIL_DISTANCE) for v in vehicles], dark)

  def _draw_own_car(self, view: View, dark: float, braking: bool) -> None:
    points = SEDAN.points
    self._draw_meshes(view, SEDAN, points[None, :, 0] + EGO_CENTER, points[None, :, 1], points[None, :, 2], [("ego", 1.0, braking, False)], dark)

  @staticmethod
  def _draw_meshes(view: View, mesh: Mesh, x: np.ndarray, y: np.ndarray, z: np.ndarray, looks: list[tuple[str, float, bool, bool]], dark: float) -> None:
    """x, y, z: already squeezed corner positions, one row each. looks: (color, alpha, brake lights, plain)."""
    count = len(mesh.points)
    screen, depth = view.project(x.ravel(), y.ravel(), z.ravel())
    screen, depth = screen.reshape(-1, count, 2), depth.reshape(-1, count)
    strips = screen[:, mesh.strips]  # vehicle, face, corner, xy
    a, b = strips[:, :, 3] - strips[:, :, 0], strips[:, :, 2] - strips[:, :, 1]  # the two diagonals
    facing = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0] < 0  # also the winding raylib draws
    order = np.argsort(-depth[:, mesh.strips].mean(axis=2), axis=1, kind="stable")
    for index, (name, alpha, braking, plain) in enumerate(looks):
      for face, strength in ((0, .16), (1, .28)):
        start = mesh.shadow + 4 * face
        draw_triangle_strip(screen[index, start:start + 4], 4, mix("shadow", dark, strength * alpha * (1.9 if name == "ego" else 1.0)))
      visible, quads = facing[index], strips[index]
      for face in order[index]:
        if not visible[face]:
          continue
        _, shade, material = mesh.faces[face]
        if material == "lamp":
          color = _lamp(braking, 5 * round(51 * alpha))
        else:
          color = mix("glass" if material == "glass" else name, dark, alpha, 1.0 if plain and material == "edge" else shade)
        draw_triangle_strip(quads[face], 4, color)

  def _stop_edges(self, scene: Scene, x: float) -> tuple[float, float]:
    path = scene.path.at(x)
    left, right = scene.line(1), scene.line(2)
    return (left.at(x) if left is not None and scene.probs[1] > .5 else path - LANE_HALF_WIDTH,
            right.at(x) if right is not None and scene.probs[2] > .5 else path + LANE_HALF_WIDTH)

  def _draw_stop_line(self, view: View, scene: Scene, notice: StopNotice, dark: float) -> None:
    x = min(notice.distance, 95.0)
    left, right = self._stop_edges(scene, x)
    corners = view.points(np.array([x, x, x + 1.2, x + 1.2]), np.array([left, right, right, left]))
    thin = 9.0 - float(corners[0, 1] - corners[3, 1])
    if thin > 0:  # never thinner than this on screen
      corners[:2, 1] += thin / 2
      corners[2:, 1] -= thin / 2
    convex(corners, mix("stop" if notice.committed else "plan", dark, self._notice_alpha))

  def _draw_notice(self, view: View, notice: StopNotice, dark: float) -> None:
    """A label in the sky, always in the same place, so it never covers traffic."""
    light = light_ahead(self.signals.lights())
    reason = "stop sign" if notice.sign else f"{light} light" if light in (RED, YELLOW) else "light or sign"
    text = ("Stopping" if notice.committed else "Planning to stop") + ": " + reason
    ahead = max(0.0, notice.distance - RADAR_TO_CAMERA)
    metric = ui_state.is_metric
    distance = f"{round(ahead / 5) * 5} m" if metric else f"{round(ahead * CV.METER_TO_FOOT / 10) * 10} ft"
    bold, medium = gui_app.font(FontWeight.BOLD), gui_app.font(FontWeight.MEDIUM)
    size, small = 50, 42
    first, second = measure_text_cached(bold, text, size), measure_text_cached(medium, distance, small)
    height, icon, pad, gap = 104.0, 72.0, 24.0, 22.0
    width = pad + icon + gap + first.x + gap + second.x + pad + 8
    left, top = view.x + (view.width - width) / 2, view.y + .03 * view.height
    alpha = self._notice_alpha
    fill = mix("stop" if notice.committed else "plan", dark, .96 * alpha)
    white = rl.Color(255, 255, 255, int(255 * alpha))
    ink = white if notice.committed else rl.Color(28, 20, 4, int(255 * alpha))
    rl.draw_rectangle_rounded(rl.Rectangle(left, top, width, height), .42, 12, fill)
    center = (left + pad + icon / 2, top + height / 2)
    if notice.sign:
      self._octagon(center, icon / 2, ink, fill)
    else:
      self._signal(center, icon / 2, ink, fill, alpha, light if light in (RED, YELLOW) else RED)
    x0 = left + pad + icon + gap
    rl.draw_text_ex(bold, text, rl.Vector2(x0, top + (height - size * FONT_SCALE) / 2), size, 0, ink)
    rl.draw_text_ex(medium, distance, rl.Vector2(x0 + first.x + gap, top + (height - small * FONT_SCALE) / 2), small, 0, ink)

  @staticmethod
  def _octagon(center: tuple[float, float], radius: float, ink: rl.Color, fill: rl.Color) -> None:
    for scale, color in ((1.0, ink), (.86, fill), (.72, ink)):
      angles = np.radians(22.5 + 45 * np.arange(8))
      convex(np.stack((center[0] + radius * scale * np.cos(angles), center[1] + radius * scale * np.sin(angles)), axis=1).astype(np.float32), color)
    bar = radius * .36
    rl.draw_rectangle_rec(rl.Rectangle(center[0] - bar, center[1] - radius * .09, 2 * bar, radius * .18), fill)

  @staticmethod
  def _signal(center: tuple[float, float], radius: float, ink: rl.Color, fill: rl.Color, alpha: float, lit: str) -> None:
    rl.draw_rectangle_rounded(rl.Rectangle(center[0] - radius * .5, center[1] - radius, radius, 2 * radius), .45, 8, ink)
    for row, name in LAMP_ROWS:
      color = rl.Color(*LIGHT_COLORS[name], int(255 * alpha)) if name == lit else rl.Color(fill.r, fill.g, fill.b, int(90 * alpha))
      rl.draw_circle_v(rl.Vector2(center[0], center[1] + row * radius), radius * .25, color)

  def _draw_signals(self, view: View, dark: float) -> None:
    """The next intersection's traffic lights, hanging from one arm. Sized to be read at a glance, not to scale."""
    shown = self.signals.shown
    if not shown:
      return
    alpha = max(head.alpha for head in shown)
    near = min(shown, key=lambda head: head.x)
    _, ground, meter = view.ground(near.x, near.y)
    tall = min(max(2.3 * meter, .115 * view.height), .19 * view.height)
    wide = .42 * tall
    top = max(ground - max(.55 * tall, 1.6 * meter) - tall, view.y + .165 * view.height)
    # The speed and the limit sign own the upper corners. A light that far to the side is not for this road anyway.
    low, high = view.x + SIGNALS_BETWEEN[0] * view.width, view.x + SIGNALS_BETWEEN[1] * view.width
    heads = sorted(((x, head) for head in shown if low < (x := view.ground(near.x, head.y)[0]) < high), key=lambda item: item[0])
    if not heads:
      return
    xs = [x for x, _ in heads]
    for _ in range(3):  # keep neighboring lights apart
      for i in range(len(xs) - 1):
        gap = 1.25 * wide - (xs[i + 1] - xs[i])
        if gap > 0:
          xs[i], xs[i + 1] = xs[i] - gap / 2, xs[i + 1] + gap / 2
    xs = [min(max(x, low), high) for x in xs]
    pole, arm = mix("pole", dark, alpha), max(5.0, .055 * tall)
    post = min(max(xs[-1] + 1.3 * wide, view.ground(near.x, near.path_y + 6.5)[0]), high + .03 * view.width)
    rl.draw_rectangle_rec(rl.Rectangle(xs[0], top + .18 * tall, post - xs[0], arm), pole)
    rl.draw_rectangle_rec(rl.Rectangle(post - arm / 2, top + .18 * tall, 1.25 * arm, max(0.0, ground - top - .18 * tall)), pole)
    for x, (_, head) in zip(xs, heads, strict=True):
      self._draw_light(x, top, wide, tall, head, dark)

  @staticmethod
  def _draw_light(x: float, top: float, wide: float, tall: float, head, dark: float) -> None:
    alpha, color = head.alpha, LIGHT_COLORS[head.color]
    row = {RED: -.6, YELLOW: 0.0, GREEN: .6}[head.color]
    lamp = rl.Vector2(x, top + tall * (.5 + .5 * row))
    glow = rl.Color(*color, int((70 + 50 * dark) * alpha))
    for grow in (.62, .46):
      rl.draw_circle_v(lamp, tall * grow, rl.Color(glow.r, glow.g, glow.b, glow.a // 3))
    rl.draw_rectangle_rounded(rl.Rectangle(x - wide / 2, top, wide, tall), .5, 8, mix("housing", dark, alpha))
    for offset, name in LAMP_ROWS:
      lit = name == head.color
      rl.draw_circle_v(rl.Vector2(x, top + tall * (.5 + .5 * offset)), tall * .135, rl.Color(*color, int(255 * alpha)) if lit else mix("unlit", dark, alpha))

  def _draw_sign(self, view: View, scene: Scene | None, dark: float) -> None:
    sign = self.sign
    if sign.alpha <= .01 or sign.x is None:
      return
    beside = scene.path.at(sign.x) + LANE_HALF_WIDTH + 1.0 if scene is not None else LANE_HALF_WIDTH + 1.0
    x, ground, meter = view.ground(sign.x, max(sign.y, beside))
    radius = min(max(.62 * meter, .05 * view.height), .10 * view.height)
    y = max(ground - max(2.4 * radius, 1.3 * meter), view.y + .165 * view.height + radius)
    x = min(x, view.x + view.width - 1.5 * radius)
    width = max(5.0, .12 * radius)
    rl.draw_rectangle_rec(rl.Rectangle(x - width / 2, y, width, max(0.0, ground - y)), mix("pole", dark, sign.alpha))
    white, red = rl.Color(255, 255, 255, int(255 * sign.alpha)), rl.Color(206, 28, 42, int(255 * sign.alpha))
    angles = np.radians(22.5 + 45 * np.arange(8))
    for scale, color in ((1.08, white), (.98, red)):
      convex(np.stack((x + radius * scale * np.cos(angles), y + radius * scale * np.sin(angles)), axis=1).astype(np.float32), color)
    font, size = gui_app.font(FontWeight.BOLD), max(16, round(.62 * radius))
    text = measure_text_cached(font, "STOP", size)
    rl.draw_text_ex(font, "STOP", rl.Vector2(x - text.x / 2, y - size * FONT_SCALE / 2), size, 0, white)
