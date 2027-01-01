from types import SimpleNamespace as NS
import unittest

from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.starpilot.longitudinal.toyota_soft_stop import HOLD_ACCEL, MAX_EASE_FRAMES, ToyotaSoftStop, eligible


def params(platform=CAR.TOYOTA_CAMRY_TSS2, hybrid=True):
  fw = [structs.CarParams.CarFw(ecu=structs.CarParams.Ecu.hybrid)] if hybrid else []
  return CarInterface.get_params(platform, {0: {}, 1: {}, 2: {}}, fw, False, False, False)


def state(speed, standstill=False, brake=False, gas=False):
  return NS(vEgo=speed, aEgo=-1.0, standstill=standstill, brakePressed=brake, gasPressed=gas, canValid=True, canTimeout=False,
            cruiseState=NS(standstill=False, enabled=True, available=True))


class TestToyotaSoftStop(unittest.TestCase):
  def test_only_the_camry_hybrid_tss2_is_eligible(self):
    self.assertTrue(eligible(params()))
    self.assertFalse(eligible(params(hybrid=False)))
    for platform in (CAR.TOYOTA_CAMRY, CAR.TOYOTA_RAV4_TSS2, CAR.TOYOTA_COROLLA_TSS2):
      self.assertFalse(eligible(params(platform)))
    stock = params()
    stock.openpilotLongitudinalControl = False
    self.assertFalse(eligible(stock))

  def test_eases_gradually_and_never_adds_braking_while_rolling(self):
    policy, previous, speed = ToyotaSoftStop(), -1.0, 1.5
    while speed > 0.05:
      output = policy.update(-1.0, -1.0, state(speed))
      self.assertGreaterEqual(output, -1.0)
      self.assertLess(output, 0.0)
      self.assertLessEqual(output - previous, 0.0201)
      previous, speed = output, speed + output * 0.01
    self.assertGreater(previous, -0.5)

  def test_emergency_braking_is_untouched_for_the_rest_of_the_stop(self):
    policy = ToyotaSoftStop()
    self.assertEqual(policy.update(-3.0, -3.0, state(1.0)), -3.0)
    self.assertEqual(policy.update(-1.0, -1.0, state(0.5)), -1.0)

  def test_firm_braking_passes_through_and_eases_once_the_planner_relaxes(self):
    policy = ToyotaSoftStop()
    self.assertEqual(policy.update(-1.8, -1.8, state(1.2)), -1.8)
    outputs = [policy.update(-1.0, -1.0, state(0.4)) for _ in range(80)]
    self.assertTrue(all(b - a <= 0.0201 for a, b in zip([-1.8, *outputs], outputs, strict=False)))
    self.assertGreater(outputs[-1], -0.5)

  def test_stronger_request_mid_ease_passes_straight_through(self):
    policy = ToyotaSoftStop()
    for _ in range(50):
      policy.update(-1.0, -1.0, state(0.4))
    self.assertEqual(policy.update(-3.0, -3.0, state(0.4)), -3.0)
    # The stopping state ignores the planner, so a hard target must still get through.
    self.assertEqual(policy.update(-0.5, -3.0, state(0.2)), -3.0)

  def test_gives_up_when_the_car_keeps_rolling(self):
    policy = ToyotaSoftStop()
    for _ in range(MAX_EASE_FRAMES + 1):
      output = policy.update(-1.0, -1.0, state(0.4))
    self.assertEqual(output, -1.0)

  def test_gives_up_as_soon_as_the_car_speeds_up(self):
    policy = ToyotaSoftStop()
    for _ in range(100):
      output = policy.update(-1.0, -1.0, state(0.4))
    self.assertGreater(output, -0.6)
    self.assertEqual(policy.update(-1.0, -1.0, state(0.55)), -1.0)
    self.assertEqual(policy.update(-1.0, -1.0, state(0.3)), -1.0)

  def test_standstill_builds_a_firm_hold(self):
    policy = ToyotaSoftStop()
    for _ in range(60):
      policy.update(-1.0, -1.0, state(0.2))
    for _ in range(70):
      output = policy.update(-0.5, -0.5, state(0.0, standstill=True))
    self.assertLessEqual(output, HOLD_ACCEL)

  def test_driver_and_departure_reset(self):
    policy = ToyotaSoftStop()
    for override in (state(0.4, brake=True), state(0.4, gas=True), state(3.0)):
      policy.update(-1.0, -1.0, state(0.4))
      self.assertEqual(policy.update(-1.0, -1.0, override), -1.0)
      self.assertEqual(policy.frames, 0)
    policy.update(-1.0, -1.0, state(0.4))
    self.assertEqual(policy.update(0.5, 0.5, state(0.4)), 0.5)

  def test_runs_through_long_control(self):
    for hybrid in (True, False):
      control, speed = LongControl(params(hybrid=hybrid)), 2.0
      while speed > 0.0:
        output = control.update(True, state(speed), -1.0, speed < 0.3, (-3.5, 2.0))
        speed += output * 0.01
      self.assertEqual(output > -0.5, hybrid)


if __name__ == '__main__':
  unittest.main()
