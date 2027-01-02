import pytest

from opendbc.car import structs
from opendbc.car.toyota import camry_launch
from opendbc.car.toyota.carcontroller import CarController
from opendbc.car.toyota.tests.test_auto_hold import setup_hold, tick_acc
from opendbc.car.toyota.values import CAR, DBC, ToyotaFlags

LONG_STATE = structs.CarControl.Actuators.LongControlState
HYBRID_FW = (structs.CarParams.CarFw(ecu=structs.CarParams.Ecu.hybrid),)


def launch(car=CAR.TOYOTA_CAMRY_TSS2, *, fw=HYBRID_FW, standstill=True, accel=0.1, state=LONG_STATE.pid, pitch=0.0):
  cp, controller, command, cs = setup_hold(car, False, car_fw=fw)
  cs.out.brakePressed = False
  cs.out.standstill = standstill
  cs.out.vEgo = 0. if standstill else 1.
  cs.out.cruiseState.enabled = True
  cs.pcm_acc_status = 8
  cs.gvc = 0.
  command.enabled = command.longActive = True
  command.actuators.accel = accel
  command.actuators.longControlState = state
  if pitch is not None:
    command.orientationNED = [0., pitch, 0.]
    controller.pitch.x = pitch
  controller.prev_accel = -2.0
  return cp, controller, command, cs


@pytest.mark.parametrize('pitch', (0.0, 0.02, -0.08))
def test_departure_skips_the_brake_unwind(pitch):
  cp, controller, command, cs = launch(pitch=pitch)
  assert -0.2 <= tick_acc(cp, controller, command, cs)['ACCEL_CMD'] <= 0.5


@pytest.mark.parametrize('kwargs', ({'standstill': False}, {'state': LONG_STATE.stopping}, {'accel': -0.5},
                                    {'pitch': 0.06}, {'pitch': None}, {'fw': ()}))
def test_unwind_is_kept_elsewhere(kwargs):
  cp, controller, command, cs = launch(**kwargs)
  assert tick_acc(cp, controller, command, cs)['ACCEL_CMD'] < -1.


def test_hold_returns_if_the_departure_is_withdrawn():
  cp, controller, command, cs = launch()
  tick_acc(cp, controller, command, cs)
  command.actuators.accel = -1.0
  command.actuators.longControlState = LONG_STATE.stopping
  values = [tick_acc(cp, controller, command, cs) for _ in range(12)]
  assert values[0]['PERMIT_BRAKING'] == 1
  assert values[-1]['ACCEL_CMD'] <= -0.9


@pytest.mark.parametrize('case', ('gas', 'interceptor', 'dashcam', 'passive', 'stock_long', 'older_camry'))
def test_gate_is_exact(case):
  cp = launch(CAR.TOYOTA_CAMRY if case == 'older_camry' else CAR.TOYOTA_CAMRY_TSS2, fw=() if case == 'gas' else HYBRID_FW)[0]
  if case == 'interceptor':
    cp.flags |= int(ToyotaFlags.GAS_INTERCEPTOR)
  elif case == 'dashcam':
    cp.dashcamOnly = True
  elif case == 'passive':
    cp.passive = True
  elif case == 'stock_long':
    cp.openpilotLongitudinalControl = False
  assert not camry_launch.enabled(cp)


def test_gate_accepts_the_hybrid():
  cp = launch()[0]
  assert camry_launch.enabled(cp)
  assert CarController(DBC[cp.carFingerprint], cp).camry_launch
