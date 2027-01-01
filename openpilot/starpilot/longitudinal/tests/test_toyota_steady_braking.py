from dataclasses import replace
import unittest

from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from openpilot.starpilot.longitudinal.toyota_steady_braking import (
  APPLY_JERK, MAX_DECEL, STOP_GAP, SteadyBraking, StoppedLead, owner_for, steady_decel,
)

DT = 0.05
LEAD = StoppedLead(True, True, 0.9, 110.0, 0.0, 0.3)


def params(platform=CAR.TOYOTA_CAMRY_TSS2, hybrid=True):
  fw = [structs.CarParams.CarFw(ecu=structs.CarParams.Ecu.hybrid)] if hybrid else []
  return CarInterface.get_params(platform, {0: {}, 1: {}, 2: {}}, fw, False, False, False)


def drive(owner, *, speed=17.0, distance=110.0, seconds=3.0, lead=LEAD, allowed=True, previous=0.0):
  """Constant-speed approach; returns every request."""
  out = []
  for _ in range(round(seconds / DT)):
    out.append(owner.update(allowed=allowed, v_ego=speed, lead=replace(lead, distance=distance), previous_target=previous))
    distance -= speed * DT
  return out


class TestSteadyBraking(unittest.TestCase):
  def test_only_the_camry_hybrid_tss2_gets_it(self):
    self.assertIsNotNone(owner_for(params(), DT))
    self.assertIsNone(owner_for(params(hybrid=False), DT))
    for platform in (CAR.TOYOTA_CAMRY, CAR.TOYOTA_RAV4_TSS2, CAR.TOYOTA_COROLLA_TSS2):
      self.assertIsNone(owner_for(params(platform), DT))

  def test_waits_for_confirmation_then_ramps(self):
    out = drive(SteadyBraking(DT))
    self.assertTrue(all(x is None for x in out[:5]))
    requests = [x for x in out if x is not None]
    self.assertGreater(len(requests), 40)
    steps = [b - a for a, b in zip([0.0, *requests], requests, strict=False)]
    self.assertGreaterEqual(min(steps), -APPLY_JERK * DT - 1e-9)
    self.assertLess(requests[-1], -1.0)

  def test_steady_rate_stops_at_the_gap(self):
    owner, speed, distance, previous, peak = SteadyBraking(DT), 17.0, 115.0, 0.0, 0.0
    while speed > 7.0:  # 0.3 s to confirm and the ease-in cost about 13 m, so a little above the ideal rate is expected.
      target = owner.update(allowed=True, v_ego=speed, lead=replace(LEAD, distance=distance), previous_target=previous)
      previous = target if target is not None else 0.0
      peak = min(peak, previous)
      distance -= speed * DT
      speed += previous * DT
    self.assertGreater(peak, -1.16 * steady_decel(17.0, 115.0))
    self.assertAlmostEqual(distance - speed ** 2 / (2 * -peak), STOP_GAP, delta=4.0)

  def test_ignores_everything_that_is_not_a_confirmed_stopped_car(self):
    nan = float('nan')
    for lead in (replace(LEAD, present=False), replace(LEAD, radar=False), replace(LEAD, model_prob=0.3), replace(LEAD, speed=4.0),
                 replace(LEAD, speed=-4.0), replace(LEAD, lateral=3.5), replace(LEAD, speed=nan), replace(LEAD, lateral=nan)):
      self.assertTrue(all(x is None for x in drive(SteadyBraking(DT), lead=lead)))
    self.assertTrue(all(x is None for x in drive(SteadyBraking(DT), allowed=False)))
    self.assertTrue(all(x is None for x in drive(SteadyBraking(DT), speed=6.0)))

  def test_plenty_of_room_adds_nothing(self):
    self.assertTrue(all(x is None for x in drive(SteadyBraking(DT), speed=10.0, distance=125.0, seconds=1.0)))

  def test_jumping_range_never_confirms(self):
    owner = SteadyBraking(DT)
    for i in range(60):
      lead = replace(LEAD, distance=100.0 if i % 2 else 80.0)
      self.assertIsNone(owner.update(allowed=True, v_ego=17.0, lead=lead, previous_target=0.0))

  def test_lost_or_departing_lead_releases_smoothly(self):
    for lead in (replace(LEAD, present=False), replace(LEAD, speed=3.0)):
      owner = SteadyBraking(DT)
      last = drive(owner)[-1]
      out = drive(owner, lead=lead, seconds=3.0)
      self.assertAlmostEqual(out[0], last + DT, places=5)
      self.assertIsNone(out[-1])

  def test_override_drops_the_request_at_once(self):
    owner = SteadyBraking(DT)
    self.assertLess(drive(owner)[-1], -0.5)
    self.assertIsNone(owner.update(allowed=False, v_ego=17.0, lead=LEAD, previous_target=-1.0))
    self.assertFalse(owner.active)

  def test_request_is_bounded_and_finite(self):
    out = drive(SteadyBraking(DT), speed=30.0, distance=120.0, seconds=5.0)
    self.assertGreaterEqual(min(x for x in out if x is not None), -MAX_DECEL)
    self.assertIsNone(SteadyBraking(DT).update(allowed=True, v_ego=float('nan'), lead=LEAD, previous_target=0.0))


if __name__ == '__main__':
  unittest.main()
