from types import SimpleNamespace as NS
import unittest

from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.starpilot.longitudinal.toyota_soft_stop import (
  EXTRA_BRAKING, FINISH_DECEL, HOLD_ACCEL, MAX_EASE_FRAMES, STALL_BRAKING, ToyotaSoftStop, eligible,
)


def params(platform=CAR.TOYOTA_CAMRY_TSS2, hybrid=True):
  fw = [structs.CarParams.CarFw(ecu=structs.CarParams.Ecu.hybrid)] if hybrid else []
  return CarInterface.get_params(platform, {0: {}, 1: {}, 2: {}}, fw, False, False, False)


def state(speed, standstill=False, brake=False, gas=False, accel=-1.0):
  return NS(vEgo=speed, aEgo=accel, standstill=standstill, brakePressed=brake, gasPressed=gas, canValid=True, canTimeout=False,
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

  def test_eases_gradually_but_keeps_slowing_request(self):
    policy, previous, speed = ToyotaSoftStop(), -1.5, 2.2
    while speed > 0.05:
      output = policy.update(-1.5, -1.5, state(speed, accel=previous))
      self.assertLessEqual(output - previous, 0.0251)
      self.assertLessEqual(output, -0.35)
      self.assertGreaterEqual(output, -1.75)
      previous, speed = output, speed + output * 0.01
    self.assertGreater(previous, -0.65)

  def test_brakes_a_little_more_when_the_car_stops_slowing(self):
    requests = []
    for accel in (-0.6, 0.2):
      policy = ToyotaSoftStop()
      for _ in range(100):
        output = policy.update(-0.3, -0.3, state(0.6, accel=accel))
      requests.append(output)
    self.assertLess(requests[1], requests[0] - 0.1)
    self.assertGreaterEqual(requests[1], -FINISH_DECEL - EXTRA_BRAKING - STALL_BRAKING - 1e-6)

  def test_new_braking_is_immediate(self):
    for stronger in (-1.2, -2.0, -3.0):
      policy = ToyotaSoftStop()
      for _ in range(80):
        policy.update(-0.4, -0.4, state(0.8, accel=-0.4))
      self.assertLessEqual(policy.update(stronger, stronger, state(0.8)), stronger)
      # The stopping state ignores the planner, so its target must get through as well.
      self.assertLessEqual(policy.update(-0.5, stronger, state(0.2)), stronger)

  def test_emergency_braking_passes_through(self):
    policy = ToyotaSoftStop()
    for _ in range(20):
      self.assertEqual(policy.update(-3.0, -3.0, state(1.0)), -3.0)

  def test_still_brakes_if_the_car_keeps_rolling(self):
    policy = ToyotaSoftStop()
    for _ in range(MAX_EASE_FRAMES + 100):
      output = policy.update(-0.2, -0.2, state(0.5, accel=0.0))
    self.assertLessEqual(output, -FINISH_DECEL)

  def test_standstill_builds_a_firm_hold(self):
    policy = ToyotaSoftStop()
    for _ in range(60):
      policy.update(-1.0, -1.0, state(0.2))
    for _ in range(70):
      output = policy.update(-0.5, -0.5, state(0.0, standstill=True))
    self.assertLessEqual(output, HOLD_ACCEL)

  def test_driver_departure_and_bad_data_reset(self):
    policy = ToyotaSoftStop()
    for override in (state(0.4, brake=True), state(0.4, gas=True), state(3.0), state(0.4, accel=float('nan'))):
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
      self.assertEqual(output > -0.8, hybrid)


if __name__ == '__main__':
  unittest.main()
