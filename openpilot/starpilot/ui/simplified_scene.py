"""What the simplified driving view shows: nearby vehicles, the planned stop and the day or night colors.

Display only. Nothing here is read by the planner or the controls.
Coordinates match modelV2: x meters ahead of the camera, y meters to the right.
"""
from dataclasses import dataclass, field
import math

from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.starpilot.traffic_lights.geometry import Light
from openpilot.starpilot.traffic_lights.sizes import STANDARD, Shape

VEHICLE_LENGTH = 4.7  # m. Radar reports the nearest face, so the drawn center is half a length farther.
MAX_AHEAD = 120.0  # m
MAX_SIDE = 12.0  # m
MOVING_SPEED = 2.5  # m/s over the ground. Signs, poles and parked cars never reach it.
MOVING_FRAMES = 4  # radar frames in a row before an object counts as a vehicle
FAR_MOVING_FRAMES = 14  # the same, far ahead or beyond the next lanes, where stray echoes are common
NEAR_ZONE = (70.0, 5.4)  # m ahead, m sideways
CONFIRM_FRAMES = 3
CAMERA_PROB = 0.5
CAMERA_MATCH = (5.0, 0.15, 1.6)  # m ahead, share of distance, m sideways
SAME_VEHICLE = (6.0, 1.7)  # m ahead, m sideways: one car often returns several radar points
FADE_IN, FADE_OUT = 0.25, 0.35  # s
GONE = 0.4  # s without a radar point before a vehicle starts to fade
POSITION_GAIN = (8.0, 9.0)  # 1/s ahead, sideways. Quick enough that cars keep up with the lane lines in a bend.
RESHAPE_S = 0.5

DARK_BELOW, LIGHT_ABOVE = 70.0, 85.0  # UI light level. Recorded days read 94-100, lit streets at night 0-64.
THEME_DWELL = 4.0  # s, longer than an underpass
THEME_FADE = 1.0  # s

COMMITTED_MIN, PLANNED_MIN = 3.0, 6.0  # m. Closer than this the line is under the car.
SIGN_MEMORY = 4.0  # s a confirmed stop sign still explains the stop after it leaves the camera's view


def _finite(*values) -> bool:
  return all(math.isfinite(value) for value in values)


@dataclass
class Vehicle:
  x: float
  y: float
  speed: float  # m/s over the ground
  seen: float
  frames: int = 1
  moving_frames: int = 0
  vehicle: bool = False  # proven to be a vehicle; stays true while this track lives, so stopped traffic remains
  camera: bool = False
  alpha: float = 0.0
  lead: bool = False
  width: float = STANDARD[0]  # m, eased toward the measured size
  height: float = STANDARD[1]


@dataclass
class VehicleTracker:
  """Turns radar points and the camera's lead into a steady list of vehicles."""
  tracks: dict = field(default_factory=dict)
  camera_lead: Vehicle | None = None

  def reset(self):
    self.tracks.clear()
    self.camera_lead = None

  def observe(self, points, lead, v_ego: float, now: float) -> None:
    """One radar update. points: (id, dRel, yRel left-positive, vRel). lead: (x, y, v, prob) from the camera, or None."""
    lead = lead if lead is not None and _finite(*lead) and lead[3] > CAMERA_PROB and lead[0] > 0 else None
    matched = False
    for track_id, d_rel, y_rel, v_rel in points:
      if not _finite(d_rel, y_rel, v_rel) or d_rel <= 0:
        continue
      x, y, speed = d_rel + RADAR_TO_CAMERA, -y_rel, v_ego + v_rel
      track = self.tracks.get(track_id)
      if track is None:
        track = self.tracks[track_id] = Vehicle(x, y, speed, now)
      else:
        elapsed = min(max(now - track.seen, 0.0), 0.2)
        track.x += (x - track.x) * min(1.0, POSITION_GAIN[0] * elapsed)
        track.y += (y - track.y) * min(1.0, POSITION_GAIN[1] * elapsed)
        track.speed, track.seen, track.frames = speed, now, track.frames + 1
      track.moving_frames = track.moving_frames + 1 if abs(speed) > MOVING_SPEED else 0
      track.camera = (lead is not None and abs(x - lead[0]) < max(CAMERA_MATCH[0], CAMERA_MATCH[1] * lead[0]) and
                      abs(y - lead[1]) < CAMERA_MATCH[2])
      matched |= track.camera
      needed = MOVING_FRAMES if x < NEAR_ZONE[0] and abs(y) < NEAR_ZONE[1] else FAR_MOVING_FRAMES
      track.vehicle |= track.moving_frames >= needed or track.camera and track.frames >= CONFIRM_FRAMES
    if lead is None or matched:
      return
    # A car the camera sees but the radar does not.
    x, y, speed, _ = lead
    car = self.camera_lead
    if car is None or abs(car.x - x) > max(CAMERA_MATCH[0], CAMERA_MATCH[1] * x):
      self.camera_lead = Vehicle(x, y, speed, now, camera=True)
    else:
      car.x, car.y = car.x + .2 * (x - car.x), car.y + .2 * (y - car.y)
      car.speed, car.seen, car.frames = speed, now, car.frames + 1
      car.vehicle |= car.frames >= 2 * CONFIRM_FRAMES

  def reshape(self, shapes: dict[int, Shape], dt: float) -> None:
    """Ease vehicles to the size measured for their radar tracks."""
    blend = min(1.0, dt / RESHAPE_S)
    for key, car in self.tracks.items():
      if (shape := shapes.get(key)) is not None:
        ease = 1.0 if car.alpha <= 0 else blend
        car.width += ease * (shape.width - car.width)
        car.height += ease * (shape.height - car.height)

  def step(self, v_ego: float, dt: float, now: float) -> list[Vehicle]:
    """Advance to this screen frame and return the vehicles to draw, farthest first."""
    shown: list[Vehicle] = []
    everything = [*self.tracks.values(), *([self.camera_lead] if self.camera_lead is not None else [])]
    # One car can return several points. Keep the point already shown, then prefer the camera's, then the oldest.
    for car in sorted(everything, key=lambda c: (c.alpha < .5, not c.camera, -c.frames)):
      car.x += (car.speed - v_ego) * dt
      fresh = now - car.seen < GONE
      wanted = (car.vehicle and fresh and 0 < car.x < MAX_AHEAD and abs(car.y) < MAX_SIDE and
                not any(abs(car.x - other.x) < SAME_VEHICLE[0] and abs(car.y - other.y) < SAME_VEHICLE[1] for other in shown))
      car.alpha = min(1.0, car.alpha + dt / FADE_IN) if wanted else max(0.0, car.alpha - dt / FADE_OUT)
      if wanted:
        shown.append(car)
    fading = [car for car in everything if car.alpha > 0 and not any(car is other for other in shown)]
    self.tracks = {key: car for key, car in self.tracks.items() if now - car.seen < GONE or car.alpha > 0}
    if self.camera_lead is not None and now - self.camera_lead.seen >= GONE and self.camera_lead.alpha <= 0:
      self.camera_lead = None
    return sorted((car for car in (*shown, *fading) if car.x > 0), key=lambda c: -c.x)


class Theme:
  """0 is the light version, 1 the dark one. Follows the camera's exposure and ignores short shade."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.dark: bool | None = None
    self.since: float | None = None
    self.mix = 0.0

  def update(self, light: float, now: float, dt: float) -> float:
    if math.isfinite(light) and light >= 0:
      if self.dark is None:
        self.dark = light < (DARK_BELOW + LIGHT_ABOVE) / 2
        self.mix = float(self.dark)
      wants = light < DARK_BELOW if not self.dark else not light > LIGHT_ABOVE
      if wants == self.dark:
        self.since = None
      elif self.since is None or now < self.since:
        self.since = now
      elif now - self.since >= THEME_DWELL:
        self.dark, self.since = wants, None
    target = float(bool(self.dark))
    self.mix += max(-dt / THEME_FADE, min(dt / THEME_FADE, target - self.mix))
    return self.mix


@dataclass
class SignalHead:
  color: str
  x: float  # m ahead
  y: float  # m right
  alpha: float = 0.0
  path_y: float = 0.0  # m right, where the planned path is at that distance
  light: Light | None = None  # None while it fades out


class Signals:
  """Traffic lights from the finder, faded and smoothed for drawing."""
  def __init__(self):
    self.heads: dict[int, SignalHead] = {}

  def reset(self):
    self.heads.clear()

  def update(self, lights: list[Light], path_at, dt: float) -> None:
    current = {light.key: light for light in lights}
    for key, light in current.items():
      x, y = light.distance * math.cos(light.bearing), light.distance * math.sin(light.bearing)
      head = self.heads.get(key)
      if head is None:
        head = self.heads[key] = SignalHead(light.color, x, y)
      blend = min(1.0, 5 * dt)
      head.x, head.y, head.color = head.x + blend * (x - head.x), head.y + blend * (y - head.y), light.color
      head.path_y = path_at(head.x) if path_at is not None else 0.0
    for key, head in self.heads.items():
      head.light = current.get(key)
      head.alpha = min(1.0, head.alpha + dt / FADE_IN) if head.light is not None else max(0.0, head.alpha - dt / FADE_OUT)
    self.heads = {key: head for key, head in self.heads.items() if head.alpha > 0 or head.light is not None}

  @property
  def shown(self) -> list[SignalHead]:
    return [head for head in self.heads.values() if head.alpha > .02]

  def lights(self) -> list[SignalHead]:
    return [head for head in self.heads.values() if head.light is not None]


def light_ahead(heads: list[SignalHead]) -> str | None:
  """The color facing the planned path, or None when the lights there disagree or none is near it."""
  if not heads:
    return None
  sides = [(abs(head.y - head.path_y), head.color) for head in heads]
  closest = min(side for side, _ in sides)
  if closest > 7.0:
    return None
  colors = {color for side, color in sides if side < closest + 2.0}
  return colors.pop() if len(colors) == 1 else None


class SignMarker:
  """One confirmed stop sign, carried along the road until the car reaches it."""
  MEMORY_S = 12.0

  def __init__(self):
    self.reset()

  def reset(self):
    self.x: float | None = None
    self.y = 0.0
    self.alpha = 0.0
    self.seen = -math.inf

  def update(self, position: tuple[float, float] | None, v_ego: float, dt: float, now: float) -> None:
    if self.x is not None:
      self.x -= v_ego * dt
    if position is not None and _finite(*position) and 3.0 < position[0] < MAX_AHEAD:
      if self.x is None or self.alpha <= 0 or abs(position[0] - self.x) > 25:
        self.x, self.y = position
      else:
        # The same look is reported several times; never push the sign away from the car.
        blend = min(1.0, 2 * dt)
        self.x, self.y = self.x + blend * (min(position[0], self.x) - self.x), self.y + blend * (position[1] - self.y)
      self.seen = now
    wanted = self.x is not None and self.x > 1.0 and now - self.seen < self.MEMORY_S
    self.alpha = min(1.0, self.alpha + dt / FADE_IN) if wanted else max(0.0, self.alpha - dt / FADE_OUT)
    if self.alpha <= 0 and not wanted:
      self.x = None


class Pace:
  """How strongly the plan speeds up (to 1) or slows down (to -1), eased so the path color never flickers."""
  STEADY = 0.12  # m/s^2, normal speed holding
  SPEED_UP, SLOW_DOWN = 0.9, 1.3  # m/s^2 for the full color
  EASE_S = 0.45

  def __init__(self):
    self.value = 0.0

  def reset(self):
    self.value = 0.0

  def update(self, target: float | None, dt: float) -> float:
    wanted = 0.0
    if target is not None and math.isfinite(target) and abs(target) > self.STEADY:
      limit = self.SPEED_UP if target > 0 else self.SLOW_DOWN
      wanted = math.copysign(min(1.0, (abs(target) - self.STEADY) / (limit - self.STEADY)), target)
    self.value += min(1.0, dt / self.EASE_S) * (wanted - self.value)
    return self.value


@dataclass(frozen=True)
class StopNotice:
  distance: float  # m from the camera
  committed: bool  # StarPilot is braking for this stop, not only planning it
  sign: bool  # the camera confirmed a stop sign; otherwise it may be a red light or an unconfirmed sign


class StopNotices:
  """A stop with no car to stop behind: first planned by the model, then committed by Enhanced Stops."""
  def __init__(self):
    self.reset()

  def reset(self):
    self.distance: float | None = None
    self.sign_at: float | None = None
    self.episode = 0
    self.episode_sign = False

  def update(self, *, v_ego: float, dt: float, now: float, sign_seen: bool, episode: int, path_end: float | None,
             planned: float | None, active: bool) -> StopNotice | None:
    """episode: nonzero while Enhanced Stops is committed. planned: the model's own stop point, when it has one."""
    if sign_seen:
      self.sign_at = now
    recent_sign = self.sign_at is not None and 0 <= now - self.sign_at <= SIGN_MEMORY
    if episode != self.episode:
      self.episode, self.distance, self.episode_sign = episode, None, False
    if not active:
      return None
    if episode:
      self.episode_sign |= recent_sign
      if self.distance is not None:
        self.distance = max(0.0, self.distance - v_ego * dt)
      target = planned if planned is not None else path_end
      if target is not None and math.isfinite(target):
        # As the planner does, only move the stop closer.
        self.distance = target if self.distance is None else min(self.distance, target)
      if self.distance is None or self.distance < COMMITTED_MIN:
        return None
      return StopNotice(self.distance, True, self.episode_sign)
    if planned is None or not math.isfinite(planned) or planned < PLANNED_MIN:
      return None
    return StopNotice(planned, False, recent_sign)
