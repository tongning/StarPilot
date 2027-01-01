"""Brake at a steady rate for a car already stopped ahead, instead of building up late.

On a 2024 Camry Hybrid LE the driving model and the lead planner needed 2-3 s to reach the braking a steady stop
requires, then overshot it by 15-40 %: the lead planner still expects an open road when the car is first recognised. Once radar and camera agree on the stopped car, request that steady rate.
The planner takes the strongest request, so this can only add braking.
"""

from dataclasses import dataclass
import math

from openpilot.starpilot.longitudinal.toyota_soft_stop import eligible

STOP_GAP = 6.0  # m
RESPONSE_TIME = 0.35  # s, measured from request to slowing
CONFIRM_SECONDS = 0.3
MAX_LEAD_SPEED = 1.5  # m/s, either direction
MAX_LATERAL = 2.5  # m. radard has already matched the radar target to the model's lead.
MIN_MODEL_PROB = 0.5
MIN_DISTANCE, MAX_DISTANCE = 15.0, 130.0  # m
MIN_ENTRY_SPEED = 8.0  # m/s
MIN_DECEL = 0.6  # m/s^2. Below this there is still plenty of time.
MAX_DECEL = 1.8  # m/s^2. Anything harder is left to the existing planners.
FADE_SPEED = (4.0, 7.0)  # m/s. The existing planners and the soft stop finish the stop.
APPLY_JERK = 1.5  # m/s^3
RELEASE_JERK = 1.0
MAX_RANGE_ERROR = 2.5  # m per update, against our own travel


@dataclass(frozen=True)
class StoppedLead:
  present: bool
  radar: bool
  model_prob: float
  distance: float
  speed: float
  lateral: float

  def usable(self) -> bool:
    return bool(self.present and self.radar and
                all(math.isfinite(x) for x in (self.model_prob, self.distance, self.speed, self.lateral)) and
                self.model_prob >= MIN_MODEL_PROB and MIN_DISTANCE <= self.distance <= MAX_DISTANCE and
                abs(self.speed) <= MAX_LEAD_SPEED and abs(self.lateral) <= MAX_LATERAL)


def steady_decel(v_ego: float, distance: float, current: float = math.inf) -> float:
  """Constant slowing that ends at the gap, allowing for the time it takes to ease in from the current request."""
  room = distance - STOP_GAP - v_ego * RESPONSE_TIME
  decel = v_ego ** 2 / (2 * room) if room > 1.0 else math.inf
  for _ in range(3):
    easing = v_ego * max(min(decel, MAX_DECEL) - current, 0.0) / (2 * APPLY_JERK)
    decel = v_ego ** 2 / (2 * (room - easing)) if room - easing > 1.0 else math.inf
  return decel


class SteadyBraking:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self):
    self.confirmed = 0.0
    self.last_distance = None
    self.active = False
    self.target = 0.0

  def _confirm(self, v_ego: float, lead: StoppedLead) -> bool:
    if not lead.usable():
      self.confirmed, self.last_distance = 0.0, None
      return False
    expected = None if self.last_distance is None else self.last_distance - v_ego * self.dt
    self.last_distance = lead.distance
    if expected is not None and abs(lead.distance - expected) > MAX_RANGE_ERROR:
      self.confirmed = 0.0  # A different object, or a bad range.
      return False
    self.confirmed += self.dt
    return self.confirmed >= CONFIRM_SECONDS - 1e-6

  def update(self, *, allowed: bool, v_ego: float, lead: StoppedLead, previous_target: float) -> float | None:
    """Return a braking request, or None when there is nothing to add."""
    if not allowed or not all(math.isfinite(x) for x in (v_ego, previous_target)):
      self.reset()
      return None
    wanted = 0.0
    if self._confirm(v_ego, lead) and (self.active or v_ego >= MIN_ENTRY_SPEED):
      decel = steady_decel(v_ego, lead.distance, -self.target if self.active else max(-previous_target, 0.0))
      if self.active or decel >= MIN_DECEL:
        if not self.active:
          self.active = True
          self.target = min(previous_target, 0.0)
        low, high = FADE_SPEED
        wanted = -min(decel, MAX_DECEL) * min(max((v_ego - low) / (high - low), 0.0), 1.0)
    if not self.active:
      return None
    self.target = min(max(wanted, self.target - APPLY_JERK * self.dt), self.target + RELEASE_JERK * self.dt)
    if self.target >= -0.01:
      self.active = False
      self.target = 0.0
      return None
    return self.target


def owner_for(cp, dt: float) -> SteadyBraking | None:
  return SteadyBraking(dt) if eligible(cp) else None
