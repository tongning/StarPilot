import unittest

from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
from openpilot.starpilot.longitudinal.toyota_brake_release import COAST_ACCEL, RELEASE_JERK, BrakeRelease, owner_for

DT = 0.05
AWAY = (True, True, 25.0, 11.5, 0.5)  # 25 m ahead, faster than our 10 m/s


def params(platform=CAR.TOYOTA_CAMRY_TSS2, hybrid=True):
  fw = [structs.CarParams.CarFw(ecu=structs.CarParams.Ecu.hybrid)] if hybrid else []
  return CarInterface.get_params(platform, {0: {}, 1: {}, 2: {}}, fw, False, False, False)


def run(owner, *, target=-1.0, frames=20, v_ego=10.0, leads=(AWAY, AWAY), model=0.5, other=1.0, allowed=True, lead_target=None):
  previous, out = target, []
  for _ in range(frames):
    previous = owner.update(target, allowed=allowed, v_ego=v_ego, leads=leads, lead_target=target if lead_target is None else lead_target,
                            model_target=model, other_target=other, previous_target=previous)
    out.append(previous)
  return out


class TestBrakeRelease(unittest.TestCase):
  def test_only_the_camry_hybrid_tss2_gets_it(self):
    self.assertIsNotNone(owner_for(params(), DT))
    self.assertIsNone(owner_for(params(hybrid=False), DT))
    for platform in (CAR.TOYOTA_CAMRY, CAR.TOYOTA_RAV4_TSS2):
      self.assertIsNone(owner_for(params(platform), DT))

  def test_releases_smoothly_and_only_to_coasting(self):
    out = run(BrakeRelease(DT))
    self.assertEqual(out[0], -1.0)  # waits for confirmation
    self.assertAlmostEqual(out[-1], COAST_ACCEL)
    self.assertLessEqual(max(b - a for a, b in zip(out, out[1:], strict=False)), RELEASE_JERK * DT + 1e-9)

  def test_keeps_braking_whenever_it_should(self):
    nan = float('nan')
    cases = {
      'no lead': {'leads': ((False, True, 25., 11.5, .5),) * 2},
      'camera only': {'leads': ((True, False, 25., 11.5, .5),) * 2},
      'not faster yet': {'leads': ((True, True, 25., 10.1, .5),) * 2},
      'lead slowing': {'leads': ((True, True, 25., 11.5, -.6),) * 2},
      'too close': {'leads': ((True, True, 11., 11.5, .5),) * 2},
      'second car slower': {'leads': (AWAY, (True, True, 30., 6., 0.))},
      'bad data': {'leads': ((True, True, nan, 11.5, .5),) * 2},
      'model wants braking': {'model': -.8},
      'blocked': {'allowed': False},
      'crawling': {'v_ego': 1.0, 'leads': ((True, True, 25., 3., .5),) * 2},
      'hard braking': {'target': -2.5},
      'braking is not for the lead': {'lead_target': 0.5},
    }
    for name, kwargs in cases.items():
      with self.subTest(name):
        target = kwargs.get('target', -1.0)
        self.assertTrue(all(x == target for x in run(BrakeRelease(DT), **kwargs)))

  def test_never_passes_what_the_model_or_cruise_allow(self):
    self.assertAlmostEqual(run(BrakeRelease(DT), model=-.25)[-1], -.25)
    self.assertAlmostEqual(run(BrakeRelease(DT), other=-.6)[-1], -.6)

  def test_braking_returns_at_once_when_the_lead_brakes(self):
    owner = BrakeRelease(DT)
    self.assertGreater(run(owner)[-1], -.2)
    self.assertEqual(run(owner, frames=1, leads=((True, True, 25., 11., -3.),) * 2)[0], -1.0)
    self.assertEqual(run(owner, frames=1)[0], -1.0)  # and has to be confirmed again

  def test_never_changes_acceleration_or_adds_braking(self):
    for target in (1.0, 0.0, -0.05):
      self.assertTrue(all(x == target for x in run(BrakeRelease(DT), target=target)))
    self.assertTrue(all(x >= -1.0 for x in run(BrakeRelease(DT))))


if __name__ == '__main__':
  unittest.main()
