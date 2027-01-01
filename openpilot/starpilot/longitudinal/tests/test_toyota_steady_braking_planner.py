"""The real planner approaching a stopped car, with and without steady braking."""
from opendbc.car import structs
from opendbc.car.toyota.interface import CarInterface
from opendbc.car.toyota.values import CAR
import pytest

from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.starpilot.longitudinal.tests.test_downhill_coast import DRIVE, NOW, Frame

DT = 0.05
SPEED = 38 * CV.MPH_TO_MS


def approach(steady, *, seen_at=116.0, seconds=16.0, override=None):
  """Experimental mode. The stopped car is only recognised at seen_at, while the planner still expects an open road."""
  fw = [structs.CarParams.CarFw(ecu=structs.CarParams.Ecu.hybrid)]
  cp = CarInterface.get_params(CAR.TOYOTA_CAMRY_TSS2, {0: {}, 1: {}, 2: {}}, fw, False, False, False)
  planner = LongitudinalPlanner(cp, init_v=SPEED)
  assert planner.steady_braking is not None
  if not steady:
    planner.steady_braking = None
  distance, speed, accel, now, out = seen_at + 1.5 * SPEED, SPEED, 0.0, NOW, []
  for _ in range(round(seconds / DT)):
    seen = distance <= seen_at
    frame = Frame(lead=False, e2e=True)
    stamp = now - 5_000_000
    frame.logMonoTime = dict.fromkeys(frame, stamp)
    frame.recv_time = dict.fromkeys(frame, stamp / 1e9)
    car = frame['carState']
    car.vCruise, car.vEgo, car.vEgoRaw, car.aEgo, car.standstill = 45 * CV.MPH_TO_KPH, speed, speed, accel, speed < 0.01
    frame['carControl'].orientationNED = [0., 0., 0.]
    # Like the recorded model: gentle while the car is far away, then a little firmer than a steady stop.
    steady_need = speed ** 2 / (2 * max(distance - 5.0, 1.0))
    confidence = min(max((seen_at - distance) / 45.0, 0.0), 1.0)
    frame['modelV2'].action.desiredAcceleration = -steady_need * 1.15 * confidence
    frame['modelV2'].action.shouldStop = speed < 0.3
    for lead in (frame['radarState'].leadOne, frame['radarState'].leadTwo):
      lead.present, lead.radar, lead.modelProb, lead.yRel = seen, True, 0.9, 0.0
      lead.dRel, lead.vRel, lead.vLead, lead.vLeadK, lead.aLeadK = distance, -speed, 0.0, 0.0, 0.0
    since_seen = None if not seen else round((seen_at - distance) / SPEED, 2)
    if override is not None and seen:
      override(since_seen, frame)
    planner.update(frame, now_ns=now, drive_id=DRIVE)
    target = float(planner.output_a_target)
    if seen:
      out.append((speed, distance, target))
    accel += DT / (0.35 + DT) * (target - accel)
    speed = max(0.0, speed + accel * DT)
    distance -= speed * DT
    now += 50_000_000
    if speed < 1.0:
      break
  return out


def reaches(out, accel):
  return next(i * DT for i, x in enumerate(out) if x[2] <= accel)


def test_earlier_and_gentler_stop_behind_a_stopped_car():
  before, after = approach(False), approach(True)
  assert min(x[2] for x in after) > min(x[2] for x in before) + 0.1
  assert reaches(after, -1.0) < reaches(before, -1.0) - 0.3
  assert 3.0 < after[-1][1] < before[-1][1] + 2.0


def test_first_second_never_asks_for_less_braking():
  for a, b in zip(approach(False)[:20], approach(True)[:20], strict=True):
    assert b[2] <= a[2] + 1e-3


@pytest.mark.parametrize('field', ['gasPressed', 'brakePressed'])
def test_driver_override_removes_it(field):
  def press(since_seen, frame):
    setattr(frame['carState'], field, since_seen >= 1.0)
  after, before = approach(True, override=press), approach(False, override=press)
  assert min(x[2] for x in after[:20]) < min(x[2] for x in before[:20]) - 0.2
  # Back to what the existing planners ask at the (now lower) speed.
  assert after[60][2] >= before[60][2] - 0.25
