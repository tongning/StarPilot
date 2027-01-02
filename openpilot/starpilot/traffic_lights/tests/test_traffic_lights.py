import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.starpilot.traffic_lights.detector import INPUT_HEIGHT, INPUT_WIDTH, crop_for
from openpilot.starpilot.traffic_lights.geometry import Approach, Light, PixelDirections, next_lights
from openpilot.starpilot.traffic_lights.sizes import Shape, VehicleSizes
from openpilot.starpilot.traffic_lights.spots import GREEN, RED, YELLOW, Spot, find_spots
from openpilot.starpilot.traffic_lights.status import MAX_AGE_NS, RoadStatus, read_status, write_status
from openpilot.starpilot.traffic_lights.tracker import LOST_S, SpotTracker
from openpilot.starpilot.traffic_lights.trafficlightsd import RoadFinder

cv2 = pytest.importorskip("cv2")
CHROMA = {RED: (100, 220), GREEN: (118, 70), YELLOW: (60, 160), "white": (128, 128), "halo": (96, 215)}
WIDTH, HEIGHT = 1928, 1208


def picture(*lamps, background=30):
  """lamps: (color, x, y, radius, burned-out core radius) in full-frame pixels."""
  luma = np.full((HEIGHT, WIDTH), background, dtype=np.uint8)
  chroma = np.full((HEIGHT // 2, WIDTH // 2, 2), 128, dtype=np.uint8)
  for color, x, y, radius, core in lamps:
    cv2.circle(luma, (x, y), radius, 150, -1)
    layer = np.ascontiguousarray(chroma)
    cv2.circle(layer, (x // 2, y // 2), radius // 2, CHROMA[color], -1)
    if core:
      cv2.circle(luma, (x, y), core, 240, -1)
      cv2.circle(layer, (x // 2, y // 2), core // 2, CHROMA["white"], -1)
    chroma = layer
  return luma, chroma


def spots(*lamps):
  return find_spots(cv2, *picture(*lamps), 0, 600)


@pytest.mark.parametrize("color", (RED, GREEN, YELLOW))
def test_lamp_color_and_place(color):
  found = spots((color, 800, 200, 14, 0))
  assert [s.color for s in found] == [color]
  assert found[0].x == pytest.approx(800, abs=3) and found[0].y == pytest.approx(200, abs=3)


def test_burned_out_red_lamp_is_one_centered_spot():
  found = [s for s in spots((RED, 800, 200, 24, 18)) if s.color == RED]
  assert len(found) == 1 and found[0].x == pytest.approx(800, abs=3) and found[0].y == pytest.approx(200, abs=3)


def test_white_lamps_long_strips_and_low_spots_are_ignored():
  assert not spots(("white", 800, 200, 14, 10))
  assert not spots((RED, 800, 700, 14, 0))
  luma, chroma = picture()
  luma[200:208, 300:900], chroma[100:104, 150:450] = 200, CHROMA[RED]
  assert not find_spots(cv2, luma, chroma, 0, 600)


def spot(color, x=800., y=200., size=20.):
  return Spot(color, x, y, size, size)


def confirmed(color=RED):
  tracker = SpotTracker()
  for i in range(3):
    tracker.update([spot(color)], i * .2)
  tracker.apply([(.5, 780, 180, 820, 290)], .4, (0, 0, WIDTH, HEIGHT))
  return tracker


def test_only_a_detected_housing_makes_a_light():
  tracker = SpotTracker()
  for i in range(3):
    tracker.update([spot(RED), spot(RED, x=400)], i * .2)
  assert not tracker.lights() and len(tracker.to_check(.4)) == 2
  tracker.apply([(.5, 780, 180, 820, 290)], .4, (0, 0, WIDTH, HEIGHT))
  assert [t.x for t in tracker.lights()] == [800.]


def test_unconfirmed_spots_are_not_checked_endlessly():
  tracker, looks = SpotTracker(), 0
  for i in range(600):
    now = i * .2
    tracker.update([spot(RED)], now)
    if tracker.to_check(now):
      looks += 1
      tracker.apply([], now, (0, 0, WIDTH, HEIGHT))
  assert 2 <= looks <= 6


def test_red_to_green_to_yellow_keeps_the_same_light():
  tracker = confirmed()
  key = tracker.lights()[0].key
  tracker.update([spot(GREEN, y=250., size=60.), spot(GREEN, x=812., y=205., size=6.)], .6)
  assert [(t.key, t.color, t.y) for t in tracker.lights()] == [(key, GREEN, 250.)]
  tracker.update([spot(YELLOW, y=225.)], .8)
  assert tracker.lights()[0].color == GREEN  # one amber look may be blur
  tracker.update([spot(YELLOW, y=225.)], 1.)
  assert tracker.lights()[0].color == YELLOW


def test_walk_signal_below_a_red_light_is_not_yellow():
  tracker = confirmed()
  for i in range(4):
    tracker.update([spot(YELLOW, y=290.)], .6 + .2 * i)
  assert all(t.color == RED for t in tracker.tracks)


@pytest.mark.parametrize("stopped", (False, True))
def test_lost_light_is_dropped_later_when_stopped(stopped):
  tracker = confirmed()
  tracker.update([], .4 + LOST_S + .2, stopped)
  assert bool(tracker.lights()) is stopped


def directions(pitch=0.):
  return PixelDirections(2648., (WIDTH / 2, HEIGHT / 2), (0., pitch, 0.))


def test_pixel_directions():
  straight = directions()
  assert straight.direction(WIDTH / 2, HEIGHT / 2) == pytest.approx((0., 0.), abs=1e-6)
  bearing, elevation = straight.direction(WIDTH / 2 + 264.8, HEIGHT / 2 - 264.8)
  assert bearing == pytest.approx(.1, abs=.001) and elevation == pytest.approx(.1, abs=.002)
  assert straight.row(.1) == pytest.approx(HEIGHT / 2 - 2648 * math.tan(.1), abs=.5)
  tilted = directions(.05)
  assert tilted.direction(WIDTH / 2, tilted.row(.03))[1] == pytest.approx(.03, abs=1e-6)


def head(key, x, elevation, color=RED, size=20.):
  return NS(key=key, x=x, y=directions().row(elevation), color=color, size=size)


def test_next_intersection_only():
  lights = next_lights([head(1, 900, .1), head(2, 1000, .098), head(3, 960, .028, GREEN, 9.)], directions())
  assert {light.key for light in lights} == {1, 2}
  assert lights[0].distance == pytest.approx((5.4 - 1.22) / math.tan(.1), rel=.02)
  assert not next_lights([head(1, 900, .01)], directions())


def light(distance):
  return [Light(1, RED, 0., distance, 5.4)]


def test_distance_counts_down_and_ignores_a_missing_lamp():
  approach = Approach()
  assert approach.update(light(80.), 10., .2, 0.)[0].distance == 80.
  for i in range(1, 6):
    distance = approach.update(light(80. - 2 * i), 10., .2, .2 * i)[0].distance
  assert distance == pytest.approx(70., abs=.5)
  assert approach.update(light(140.), 0., .2, 1.2)[0].distance < 75.
  assert approach.update([], 0., .2, 1.4) == [] and approach.distance is not None
  approach.update([], 0., .2, 5.)
  assert approach.distance is None


def test_crop_holds_the_first_spot_and_stays_inside():
  for x, y in ((5, 5), (960, 300), (1925, 1200)):
    left, top = crop_for([spot(RED, x, y), spot(RED, x - 200, y)], WIDTH, HEIGHT, 1.5)
    assert 0 <= left <= x <= left + INPUT_WIDTH * 1.5 <= WIDTH + 1 and 0 <= top <= y <= top + INPUT_HEIGHT * 1.5 <= HEIGHT + 1


def test_status_round_trip_and_rejection(tmp_path):
  path = tmp_path / "lights.json"
  assert read_status(path, 10) is None
  write_status(path, 1000, RoadStatus([Light(4, GREEN, -.05, 61.24, 5.2)], {7: Shape(1.852, 1.5)}))
  assert read_status(path, 2000) == RoadStatus([Light(4, GREEN, -.05, 61.2, 5.2)], {7: Shape(1.85, 1.5)})
  assert read_status(path, 1000 + MAX_AGE_NS) is None and read_status(path, 10) is None
  for bad in ("", "[]", '{"version":1,"stamp":1,"lights":[],"shapes":[]}', '{"version":3,"stamp":1,"lights":[[1]],"shapes":[]}',
              json.dumps({"version": 3, "stamp": 1}), "x" * 5000):
    path.write_text(bad)
    assert read_status(path, 2) is None
  path.write_text('{"version":3,"stamp":1,"lights":[[1,"purple",0,10,5],[2,"red",0,-4,5]],"shapes":[[3,99,2]]}')
  assert read_status(path, 2) == RoadStatus()


CROP = (0, 0, WIDTH, HEIGHT)


def box(kind, x, y, width, height):
  """The camera's box of a vehicle with its rear at x ahead, y right, seen on a flat road."""
  scale = 2648. / x
  left, bottom = WIDTH / 2 + scale * (y - width / 2), HEIGHT / 2 + scale * 1.22
  return kind, left, bottom - scale * height, left + scale * width, bottom


def measure(*boxes, points, looks=3):
  sizes = VehicleSizes()
  for i in range(looks):
    sizes.refresh(points, i * 2.)
    sizes.observe(list(boxes), points, directions(), CROP, i * 2.)
  return sizes


def test_vehicle_size_from_camera_and_radar():
  points = [(1, 40., 0.), (2, 41., .3), (3, 30., 3.4)]
  sizes = measure(box("truck", 40., 0., 2.5, 3.5), points=points).shapes()
  assert (sizes[1].width, sizes[1].height) == pytest.approx((2.5, 3.5), abs=.05) and sizes[2].height == sizes[1].height and 3 not in sizes


def test_visible_side_of_a_vehicle_in_the_next_lane_does_not_widen_it():
  # Box of a 1.8 m wide car whose rear middle is 3.4 m right: the near side shows all the way to its front.
  rear, front = 2648. / 30., 2648. / 34.5
  left, bottom = WIDTH / 2 + front * 2.5, HEIGHT / 2 + rear * 1.22
  seen = ("car", left, bottom - rear * 1.5, WIDTH / 2 + rear * 4.3, bottom)
  shape = measure(seen, points=[(1, 30., 2.7)]).shapes()[1]
  assert shape.width == pytest.approx(1.8, abs=.15)


def test_size_needs_two_looks_and_a_believable_height():
  points = [(1, 40., 0.)]
  assert not measure(box("car", 40., 0., 1.8, 1.5), points=points, looks=1).shapes()
  night = measure(box("car", 40., 0., 1.7, .6), points=points)
  assert not night.shapes()


def test_hidden_cut_off_and_wrong_distance_vehicles_are_not_measured():
  points = [(1, 40., 0.), (2, 20., .8)]
  assert 1 not in measure(box("car", 40., 0., 1.8, 1.5), box("car", 20., .8, 1.8, 1.5), points=points).shapes()
  assert not measure(("car", 0., 500., 300., 800.), points=[(1, 12., -4.)]).shapes()
  assert not measure(box("car", 40., 0., 1.8, 1.5), points=[(1, 80., 0.)]).shapes()


def test_sizes_are_wanted_until_known_and_forgotten_with_the_track():
  points = [(1, 40., 0.)]
  sizes = measure(box("motorcycle", 40., 0., .8, 1.5), points=points)
  assert sizes.shapes() == {1: Shape(.9, 1.5)} and not sizes.wanted(points) and sizes.wanted([(9, 40., 0.)]) and not sizes.wanted([(9, 5., 0.)])
  sizes.refresh([], 20.)
  assert not sizes.known


def test_lamps_are_checked_before_vehicles_are_measured():
  calls = []
  detector = NS(boxes=lambda image: calls.append("lights") or [], vehicles=lambda image: calls.append("vehicles") or [])

  def now_or_never(function, *args):
    result = function(*args)
    return NS(done=lambda: True, result=lambda: result)
  finder = RoadFinder(detector, now_or_never)
  dark, lamp = picture(), picture((RED, 800, 200, 14, 0))
  for i in range(40):
    finder.update(*lamp, directions(), 10., i * .2, True, [(1, 40., 0.)])
  assert calls[0] == "lights" and "vehicles" in calls
  calls.clear()
  finder.update(*dark, directions(), 10., 100., False, [(1, 40., 0.)])
  assert not calls  # stands aside while the driving model is behind


def test_detector_runs_and_finds_nothing_in_an_empty_picture():
  from openpilot.starpilot.traffic_lights.detector import RoadDetector
  detector, empty = RoadDetector(cv2), np.full((INPUT_HEIGHT, INPUT_WIDTH, 3), 90, dtype=np.uint8)
  assert detector.boxes(empty) == [] and detector.vehicles(empty) == []


def test_finder_runs_only_with_the_simplified_view():
  from openpilot.system.manager.process_config import managed_processes
  process = managed_processes["traffic_lights"]
  params = lambda value: NS(get=lambda key, return_default=False: value)  # noqa: E731
  assert process.should_run(True, params(5), None)
  assert not process.should_run(False, params(5), None) and not process.should_run(True, params(2), None) and not process.should_run(True, params(None), None)


def test_a_failed_finder_restarts_and_never_stops_driving():
  from openpilot.system.manager.process_config import managed_processes
  from openpilot.system.manager.process_health import driving_process_failures
  failed = NS(name="traffic_lights", shouldBeRunning=True, running=False)
  assert managed_processes["traffic_lights"].restart_on_exit
  assert driving_process_failures([failed]) == set()
  assert driving_process_failures([failed, NS(name="plannerd", shouldBeRunning=True, running=False)]) == {"plannerd"}
