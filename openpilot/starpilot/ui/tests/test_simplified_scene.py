import math

import pytest

from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.starpilot.traffic_lights.geometry import Light
from openpilot.starpilot.traffic_lights.sizes import Shape
from openpilot.starpilot.ui.simplified_scene import GONE, Pace, Signals, SignMarker, StopNotices, Theme, VehicleTracker, light_ahead

DT = .05


def drive(tracker, frames, points, v_ego=15., lead=None, start=0.):
  shown = []
  for i in range(frames):
    now = start + i * DT
    tracker.observe(points(i), lead, v_ego, now)
    shown = tracker.step(v_ego, DT, now)
  return shown


def visible(vehicles):
  return [v for v in vehicles if v.alpha > .5]


def test_moving_neighbor_appears_in_its_lane():
  shown = visible(drive(VehicleTracker(), 20, lambda i: [(7, 20., 3.5, 0.)]))
  assert len(shown) == 1
  assert shown[0].x == pytest.approx(20. + RADAR_TO_CAMERA, abs=.5) and shown[0].y == pytest.approx(-3.5, abs=.1)


@pytest.mark.parametrize('y', (0., 5.))
def test_stationary_objects_are_not_vehicles(y):
  assert not drive(VehicleTracker(), 40, lambda i: [(7, 60. - 15 * DT * i, y, -15.)])


def test_stopped_car_needs_the_camera_to_agree():
  lead = (40. + RADAR_TO_CAMERA, 0., 0., .9)
  assert visible(drive(VehicleTracker(), 20, lambda i: [(7, 40., 0., 0.)], v_ego=0., lead=lead))
  assert not drive(VehicleTracker(), 20, lambda i: [(7, 40., 0., 0.)], v_ego=0., lead=(*lead[:3], .2))


def test_traffic_that_stops_stays_visible():
  tracker = VehicleTracker()
  drive(tracker, 20, lambda i: [(7, 20., 3.5, 0.)])
  assert visible(drive(tracker, 60, lambda i: [(7, 20., 3.5, 0.)], v_ego=0., start=1.))


def test_one_car_with_two_radar_points_is_drawn_once():
  assert len(visible(drive(VehicleTracker(), 20, lambda i: [(7, 20., 0., 0.), (8, 23., .5, 0.)]))) == 1


def test_cars_in_both_neighbor_lanes_stay_separate():
  assert len(visible(drive(VehicleTracker(), 20, lambda i: [(7, 20., 3.5, 0.), (8, 20., 0., 0.), (9, 20., -3.5, 0.)]))) == 3


def test_camera_only_car_is_drawn_and_a_lost_car_fades():
  tracker = VehicleTracker()
  assert visible(drive(tracker, 20, lambda i: [], lead=(30., 0., 15., .9)))
  now = 20 * DT
  while now < 20 * DT + GONE + .5:
    shown = tracker.step(15., DT, now)
    now += DT
  assert not shown and not tracker.tracks and tracker.camera_lead is None


def test_bad_numbers_are_ignored():
  tracker = VehicleTracker()
  assert not drive(tracker, 10, lambda i: [(1, math.nan, 0., 0.), (2, 10., math.inf, 0.), (3, -5., 0., 0.)], lead=(math.nan, 0., 0., 1.))


def theme_after(theme, light, seconds, start=0.):
  mix = 0.
  for i in range(int(seconds / DT)):
    mix = theme.update(light, start + i * DT, DT)
  return mix


@pytest.mark.parametrize('light,dark', ((99., 0.), (0., 1.), (60., 1.)))
def test_theme_starts_right_without_a_fade(light, dark):
  assert Theme().update(light, 0., DT) == dark


def test_short_shade_does_not_change_the_theme_but_night_does():
  theme = Theme()
  theme_after(theme, 98., 5.)
  assert theme_after(theme, 10., 3., 5.) == 0.
  assert theme_after(theme, 98., 2., 8.) == 0.
  assert theme_after(theme, 10., 8., 10.) == 1.
  assert theme_after(theme, 75., 20., 18.) == 1.  # between the limits keeps the current one
  assert theme_after(theme, -1., 20., 40.) == 1.  # no camera reading


def notice(notices, **kwargs):
  values = {'v_ego': 10., 'dt': DT, 'now': 1., 'sign_seen': False, 'episode': 0, 'path_end': None, 'planned': None, 'active': True}
  return notices.update(**(values | kwargs))


def test_planned_then_committed_stop():
  notices = StopNotices()
  planned = notice(notices, planned=45.)
  assert planned is not None and not planned.committed and not planned.sign
  committed = notice(notices, episode=5, planned=44., path_end=80.)
  assert committed is not None and committed.committed and committed.distance == 44.


def test_committed_distance_counts_down_and_never_jumps_away():
  notices = StopNotices()
  first = notice(notices, episode=5, path_end=60.)
  second = notice(notices, episode=5, path_end=70.)
  assert first is not None and second is not None and second.distance == pytest.approx(60. - 10. * DT)


def test_sign_label_needs_a_confirmed_sign_and_lasts_for_that_stop():
  notices = StopNotices()
  assert not notice(notices, episode=5, path_end=40.).sign
  assert notice(notices, episode=5, path_end=39., sign_seen=True, now=2.).sign
  assert notice(notices, episode=5, path_end=20., now=12.).sign
  assert not notice(notices, episode=99, path_end=40., now=30.).sign


def test_no_notice_without_a_stop_or_when_not_controlling_speed():
  assert notice(StopNotices(), path_end=80.) is None
  assert notice(StopNotices(), episode=5, planned=30., path_end=30., active=False) is None
  assert notice(StopNotices(), episode=5) is None


def signals(*lights):
  shown = Signals()
  for _ in range(10):
    shown.update([Light(i, color, bearing, 40., 5.4) for i, (color, bearing) in enumerate(lights)], lambda x: 0., DT)
  return shown


def test_signals_fade_in_and_out():
  shown = signals(('red', 0.))
  assert shown.shown[0].alpha == 1. and shown.shown[0].x == pytest.approx(40.)
  for _ in range(20):
    shown.update([], None, DT)
  assert not shown.heads


@pytest.mark.parametrize('lights,color', (
  ((('red', 0.), ('red', .08)), 'red'), ((('red', -.2), ('green', .01)), 'green'), ((('red', .0), ('green', .02)), None),
  ((('red', .3),), None), ((), None)))
def test_light_for_the_planned_path(lights, color):
  assert light_ahead(signals(*lights).lights()) == color


def test_stop_sign_travels_with_the_road_and_goes_away():
  sign, now = SignMarker(), 0.
  while now < .5:
    sign.update((30., 4.), 10., DT, now)
    now += DT
  assert sign.alpha == 1. and sign.x == pytest.approx(25., abs=1.)
  while now < 4.:
    sign.update(None, 10., DT, now)
    now += DT
  assert sign.x is None and sign.alpha == 0.


@pytest.mark.parametrize('target,value', ((None, 0.), (.1, 0.), (-.1, 0.), (2., 1.), (-3., -1.), (math.nan, 0.)))
def test_pace_settles_on_what_the_plan_wants(target, value):
  pace = Pace()
  for _ in range(100):
    pace.update(target, DT)
  assert pace.value == pytest.approx(value, abs=.01)


def test_pace_ignores_a_flicker():
  pace = Pace()
  for _ in range(100):
    pace.update(-1.3, DT)
  assert pace.update(1., DT) < -.7


def test_vehicle_grows_to_its_measured_size():
  tracker = VehicleTracker()
  drive(tracker, 20, lambda i: [(7, 20., 3.5, 0.)])
  car = tracker.tracks[7]
  tracker.reshape({7: Shape(2.5, 3.6), 99: Shape(1., 1.)}, DT)
  assert 1.5 < car.height < 2.
  for _ in range(100):
    tracker.reshape({7: Shape(2.5, 3.6)}, DT)
  assert (car.width, car.height) == pytest.approx((2.5, 3.6), abs=.01)
