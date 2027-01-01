"""Ease the last metre of an ordinary Camry Hybrid TSS2 stop, then hold firmly.

Measured on 18 stops of a 2024 Camry Hybrid LE: deceleration follows the request about 0.35 s late, so the
request has to be low before the wheels stop.
"""

import math

import numpy as np

from opendbc.car.toyota.values import CAR, ToyotaFlags
from openpilot.common.realtime import DT_CTRL

ENTRY_SPEED = 1.5  # m/s
FLOOR_BP = (0.0, 0.3, 0.8, ENTRY_SPEED)
FLOOR_V = (-0.25, -0.35, -0.65, -1.60)
MAX_BRAKING = -1.6  # A stronger request is never eased.
EMERGENCY_BRAKING = -2.5  # After a request this strong, the rest of the stop is never eased.
RELEASE_RATE = 2.0  # m/s^3
MAX_EASE_FRAMES = int(4.0 / DT_CTRL)  # Give up easing if the car has not stopped by then.
MAX_SPEED_GAIN = 0.1  # m/s. Easing ends at once if the car starts to pick up speed.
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
    self.done = False
    self.last = None
    self.lowest_speed = math.inf

  def update(self, output: float, a_target: float, CS) -> float:
    """Return the braking request, no weaker than the speed-based floor allows."""
    if (not all(math.isfinite(x) for x in (output, a_target, CS.vEgo)) or CS.vEgo > ENTRY_SPEED or output >= 0.0 or
        a_target >= 0.1 or CS.brakePressed or CS.gasPressed):
      self.reset()
      return output
    previous = output if self.last is None else self.last
    if CS.standstill:
      # Stopped: build holding brake where it cannot be felt, and never ease this stop again.
      self.done = True
      self.last = min(output, max(previous - HOLD_RATE * DT_CTRL, HOLD_ACCEL))
      return self.last
    self.frames += 1
    self.lowest_speed = min(self.lowest_speed, CS.vEgo)
    request = min(output, a_target)
    if (request < EMERGENCY_BRAKING or self.frames > MAX_EASE_FRAMES or
        CS.vEgo > self.lowest_speed + MAX_SPEED_GAIN):
      self.done = True
    if self.done or request < MAX_BRAKING:
      self.last = request  # Native braking, without latching an earlier peak.
      return self.last
    floor = float(np.interp(CS.vEgo, FLOOR_BP, FLOOR_V))
    self.last = min(max(output, floor), previous + RELEASE_RATE * DT_CTRL)
    return self.last
