"""Release the standstill brake hold at once when a Camry Hybrid TSS2 departs.

The hold reaches -2 m/s^2. Unwinding it at the normal rate kept the brakes on for about 0.6 s after the planner
had already asked to go (measured on a 2024 Camry Hybrid LE).
"""
from opendbc.car.toyota.values import CAR, ToyotaFlags

MAX_UPHILL_PITCH = 0.03  # rad. Steeper climbs keep the gradual release so the car cannot roll back.


def enabled(cp):
  return bool(cp is not None and cp.brand == 'toyota' and cp.carFingerprint == CAR.TOYOTA_CAMRY_TSS2 and
              cp.flags & ToyotaFlags.HYBRID and not cp.flags & ToyotaFlags.GAS_INTERCEPTOR and
              cp.openpilotLongitudinalControl and not cp.dashcamOnly and not cp.passive and not cp.notCar)
