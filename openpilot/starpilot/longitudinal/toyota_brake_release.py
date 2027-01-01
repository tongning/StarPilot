"""Let go of leftover lead braking once the car ahead is clearly pulling away with room to spare.

On a 2024 Camry Hybrid LE the lead planner kept braking for about a second after the lead had become the faster car.
This only ever relaxes that planner, only up to coasting, and never past what the driving model or cruise allow.
"""

import math

from openpilot.starpilot.longitudinal.toyota_soft_stop import eligible
from openpilot.starpilot.longitudinal.traffic_coast import hard_stop_clear

COAST_ACCEL = -0.1  # m/s^2. Never ask for acceleration here.
MIN_SPEED = 2.0  # m/s. Stops belong to the soft stop.
MIN_LEAD_ADVANTAGE = 0.3  # m/s faster than us
MIN_LEAD_ACCEL = -0.2  # m/s^2
MIN_HEADWAY = 1.3  # s
MIN_GAP = 7.0  # m
MAX_RELAXED_BRAKING = -2.0  # m/s^2. Harder requests are left alone.
MODEL_ALLOWS = -0.3  # m/s^2. The model must not want real braking itself.
CONFIRM_SECONDS = 0.15
RELEASE_JERK = 3.0  # m/s^3


def pulling_away(v_ego: float, lead) -> bool:
  present, radar, distance, speed, accel = lead
  return bool(present and radar and all(math.isfinite(x) for x in (distance, speed, accel)) and
              speed >= v_ego + MIN_LEAD_ADVANTAGE and accel >= MIN_LEAD_ACCEL and
              distance >= max(MIN_GAP, MIN_HEADWAY * v_ego) and hard_stop_clear(distance, v_ego, speed))


class BrakeRelease:
  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self):
    self.confirmed = 0.0
    self.last = None

  def update(self, target: float, *, allowed: bool, v_ego: float, leads, lead_target: float, model_target: float,
             other_target: float, previous_target: float) -> float:
    """leads: (present, radar, distance, speed, accel) for both radar leads; other_target: strongest non-lead request."""
    values = (target, v_ego, lead_target, model_target, other_target, previous_target)
    near = [lead for lead in leads if lead[0]]
    if (not allowed or not all(math.isfinite(x) for x in values) or v_ego < MIN_SPEED or not near or
        not all(pulling_away(v_ego, lead) for lead in near) or model_target < MODEL_ALLOWS):
      self.reset()
      return target
    self.confirmed += self.dt
    # Only the lead planner's own braking is relaxed.
    if (self.confirmed < CONFIRM_SECONDS - 1e-6 or target >= COAST_ACCEL or target < MAX_RELAXED_BRAKING or
        lead_target > target + 1e-3):
      self.last = None
      return target
    start = previous_target if self.last is None else self.last
    limit = min(COAST_ACCEL, model_target, other_target)
    self.last = max(target, min(limit, max(start, target) + RELEASE_JERK * self.dt))
    return self.last


def owner_for(cp, dt: float) -> BrakeRelease | None:
  return BrakeRelease(dt) if eligible(cp) else None
