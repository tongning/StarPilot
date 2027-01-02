from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from openpilot.selfdrive.ui.onroad import augmented_road_view as road_view
from openpilot.starpilot.ui import simplified_road as simplified
from openpilot.starpilot.ui.appearance_preferences import CameraViewChoice
from openpilot.starpilot.ui.camera_selection import selected_camera_stream
from openpilot.starpilot.ui.onroad import FULL_CONTROL, STEERING_ONLY, simplified_edge_color
from openpilot.starpilot.ui.onroad_state import AlertSize, OnroadAlert, OnroadState
from openpilot.starpilot.ui.raylib import rl
from openpilot.starpilot.ui.status_edge import COLORS

RECT = rl.Rectangle(30, 30, 2100, 1020)


def test_view_projects_ahead_up_and_right_to_the_right():
  view = simplified.View(RECT)
  points, depth = view.project(np.array([5., 50., 50.], dtype=np.float32), np.array([0., 0., 3.], dtype=np.float32))
  assert points[1, 1] < points[0, 1] and points[2, 0] > points[1, 0] and (depth > 0).all()
  assert points[0, 0] == pytest.approx(RECT.x + RECT.width / 2)


def test_distance_is_squeezed_in_order_and_far_cars_stay_readable():
  x = np.array([-3., 0., 5., 20., 50., 110.], dtype=np.float32)
  placed = simplified.squeeze(x)
  assert (np.diff(placed) > 0).all() and placed[0] == -3. and placed[2] == pytest.approx(5., abs=.5) and placed[-1] < 42.
  view = simplified.View(RECT)
  width = lambda distance: 1.85 * view.ground(distance, 0.)[2]  # noqa: E731
  assert width(20.) > 120 and width(50.) > 95 and width(8.) > width(20.) > width(50.)


@pytest.mark.parametrize('distance', (10., 30., 60., 100.))
def test_a_centered_car_stays_inside_its_drawn_lane(distance):
  view = simplified.View(RECT)
  for lane in (-3.6, 0., 3.6):
    left, middle, right = (view.ground(distance, lane + side)[0] for side in (-1.8, 0., 1.8))
    half = 1.85 / 2 * view.ground(distance, lane)[2]
    assert middle - half > left and middle + half < right
    assert middle - left == pytest.approx(right - middle, rel=.01)


def test_own_car_and_road_are_inside_the_view():
  view = simplified.View(RECT)
  points, _ = view.project(simplified.SEDAN.points[:, 0] + simplified.EGO_CENTER, simplified.SEDAN.points[:, 1], simplified.SEDAN.points[:, 2])
  assert points[:, 1].max() < RECT.y + .87 * RECT.height and points[:, 1].min() > RECT.y + .5 * RECT.height


def test_drawn_polygons_all_wind_the_way_raylib_shows(monkeypatch):
  drawn = []
  monkeypatch.setattr(simplified, 'draw_triangle_strip', lambda points, count, color: drawn.append(np.array(points[:3])))
  view = simplified.View(RECT)
  simplified.SimplifiedRoad(lambda: None)._draw_blocks(view, [(60., 3.5, 0., 'car', 1., 1.85, 1.5), (30., -3.5, .1, 'car', 1., 2.6, 3.4)], 0.)
  simplified.SimplifiedRoad(lambda: None)._draw_own_car(view, 0., True)
  simplified.convex(np.array([(0, 0), (10, 0), (10, 10), (0, 10)], dtype=np.float32), rl.WHITE)
  x = np.array([5., 20.], dtype=np.float32)
  simplified.ribbon(view.points(x, -1.), view.points(x, 1.), rl.WHITE)
  assert len(drawn) > 8
  for a, b, c in drawn:
    assert (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-3


@pytest.mark.parametrize('failing', (False, True))
def test_view_choice_and_fallback_to_the_camera(monkeypatch, failing):
  monkeypatch.setattr(road_view.AugmentedRoadView, '__del__', lambda self: None, raising=False)
  view = road_view.AugmentedRoadView.__new__(road_view.AugmentedRoadView)
  view._simplified_failed_frame, view._simplified_road = None, Mock()
  if failing:
    view._simplified_road.render.side_effect = ValueError
  view._switch_stream_if_needed = Mock(return_value=None)  # None paints black and ends the camera path
  monkeypatch.setattr(road_view, 'ui_state', NS(started=True, started_frame=3, replay_clock=None, sm={}))
  monkeypatch.setattr(road_view.rl, 'draw_rectangle_rec', Mock())
  monkeypatch.setattr(road_view.cloudlog, 'exception', Mock())

  def layer(view_choice, reverse=False):
    return view.render_camera_model_layer(RECT, camera_view=view_choice, reverse_driver=reverse, poll_camera=False)

  assert layer(CameraViewChoice.SIMPLIFIED) is (not failing)
  assert view._switch_stream_if_needed.called is failing
  if failing:
    assert layer(CameraViewChoice.SIMPLIFIED) is False  # stays on the camera for this drive
    assert road_view.cloudlog.exception.call_count == 1
  view._switch_stream_if_needed.reset_mock()
  assert layer(CameraViewChoice.STANDARD) is False and layer(CameraViewChoice.SIMPLIFIED, True) is False
  assert view._switch_stream_if_needed.call_count == 2


def test_small_screen_shows_the_standard_camera():
  assert selected_camera_stream(CameraViewChoice.SIMPLIFIED, reverse_driver=False, current='wide', available={'narrow', 'wide'},
                                experimental=True, speed=0., narrow='narrow', wide='wide', driver='driver') == 'narrow'


def rgb(color):
  return color.r, color.g, color.b


def test_path_is_red_when_slowing_green_when_speeding_up_and_blue_otherwise():
  steps = simplified.PACE_STEPS
  slow, steady, fast = (rgb(simplified._path_color(pace, 0, 255)) for pace in (-steps, 0, steps))
  assert slow[0] > 200 > slow[1] and steady[2] > 200 > steady[0] and fast[1] > 200 > fast[2]


@pytest.mark.parametrize('changes,expected', (
  ({'lateral_active': True}, STEERING_ONLY),
  ({'lateral_active': True, 'longitudinal_active': True}, FULL_CONTROL),
  ({'lateral_active': True, 'longitudinal_active': True, 'e2e_slowdown': 'Stopping'}, FULL_CONTROL),
  ({'lateral_active': True, 'longitudinal_active': True, 'longitudinal_overridden': True}, STEERING_ONLY),
  ({}, (18, 40, 57)),
  ({'lateral_active': True, 'longitudinal_active': True, 'alert': OnroadAlert(size=AlertSize.MID, text1='Lane change')}, FULL_CONTROL),
  ({'lateral_active': True, 'longitudinal_active': True, 'alert': OnroadAlert(size=AlertSize.FULL, critical=True)}, (18, 40, 57)),
))
def test_border_shows_who_is_driving(changes, expected):
  color = simplified_edge_color(OnroadState(engaged=True, camera_available=True, speed_mps=10., cruise_kph=50., speed_limit=None, **changes))
  assert rgb(color) == expected
  if expected in (STEERING_ONLY, FULL_CONTROL):
    assert expected not in COLORS  # the border animates only its own colors, so this one stays solid
