"""Ease the last metres of an ordinary Camry Hybrid TSS2 stop, then hold firmly.

Below about 1 m/s this car pushes itself forward with roughly 0.5 m/s^2, and its brakes take a second or two to
learn that. A fixed, low request therefore lets the car stop slowing and creep. Aim for a slowing rate that falls
with speed and correct the request with the measured rate, as a driver's foot does.
Tuned on 23 recorded stops of a 2024 Camry Hybrid LE.
"""

import math

from opendbc.car.toyota.values import CAR, ToyotaFlags
from openpilot.common.realtime import DT_CTRL

ENTRY_SPEED = 2.25  # m/s
FINISH_DECEL = 0.50  # m/s^2 requested as the wheels stop. The car's push leaves about 0.3-0.4.
DECEL_PER_SPEED = 0.45  # 1/s
CORRECTION_GAIN = 0.15
EXTRA_BRAKING = 0.20  # m/s^2. Limit on braking beyond the planner or the finish rate.
STALL_BRAKING = 0.10  # m/s^2 more, only while the car has almost stopped slowing.
STALL_DECEL = 0.25
STALL_SPEED = 1.5
MIN_MEASURED_SPEED = 0.3  # m/s. Measured slowing is unreliable as the wheel sensors drop out.
RELEASE_RATE = 2.5  # m/s^3
APPLY_RATE = 1.1  # m/s^3, for corrections only. New planner braking is never rate limited.
EMERGENCY_BRAKING = -2.5
NEW_BRAKING = 0.4  # m/s^2. The planner asking for this much more than before is a new need to brake.
MAX_EASE_FRAMES = int(5.0 / DT_CTRL)  # Then stop easing and brake at least at the finish rate.
HOLD_ACCEL = -1.0
HOLD_RATE = 1.5  # m/s^3, applied only once the wheels have stopped.


def eligible(cp) -> bool:
  return bool(cp.brand == 'toyota' and cp.carFingerprint == CAR.TOYOTA_CAMRY_TSS2 and cp.flags & ToyotaFlags.HYBRID and
              cp.openpilotLongitudinalControl and not (cp.passive or cp.dashcamOnly or cp.notCar))


class ToyotaSoftStop:
  def __init__(self):
    self.reset()

  def reset(self):
    self.frames = 0
    self.last = None
    self.gentlest = -math.inf

  def update(self, output: float, a_target: float, CS) -> float:
    if (not all(math.isfinite(x) for x in (output, a_target, CS.vEgo, CS.aEgo)) or CS.vEgo > ENTRY_SPEED or output >= 0.0 or
        a_target >= 0.1 or CS.brakePressed or CS.gasPressed):
      self.reset()
      return output
    previous = output if self.last is None else self.last
    if CS.standstill:
      # Stopped: build holding brake where it cannot be felt.
      self.last = min(output, max(previous - HOLD_RATE * DT_CTRL, HOLD_ACCEL))
      return self.last
    self.frames += 1
    request = min(output, a_target)
    self.gentlest = max(self.gentlest, a_target)
    if request < EMERGENCY_BRAKING or a_target < self.gentlest - NEW_BRAKING:
      self.last = min(request, previous) if a_target < previous else request
      return self.last
    if self.frames > MAX_EASE_FRAMES:
      self.last = max(min(request, -FINISH_DECEL), previous - APPLY_RATE * DT_CTRL)
      return self.last

    speed = max(CS.vEgo, 0.0)
    slowing = -CS.aEgo
    planned = max(FINISH_DECEL, -a_target)
    wanted = min(FINISH_DECEL + DECEL_PER_SPEED * speed, planned)
    shortfall = stall = 0.0
    if speed > MIN_MEASURED_SPEED:
      shortfall = wanted - slowing
      if speed < STALL_SPEED:
        stall = STALL_BRAKING * min(max((STALL_DECEL - slowing) / STALL_DECEL, 0.0), 1.0)
    eased = max(-wanted - CORRECTION_GAIN * shortfall - stall, -planned - EXTRA_BRAKING - stall)
    self.last = min(max(eased, previous - APPLY_RATE * DT_CTRL), previous + RELEASE_RATE * DT_CTRL, -0.1)
    return self.last
