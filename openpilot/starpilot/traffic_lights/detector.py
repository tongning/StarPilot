"""Recognize traffic light housings and vehicles with YOLOX-nano (Apache 2.0, see assets/PROVENANCE.md)."""
from pathlib import Path

import numpy as np

MODEL = Path(__file__).parent / "assets" / "yolox_nano_road.onnx"
INPUT_HEIGHT, INPUT_WIDTH = 224, 416
THRESHOLD = .20
CLASSES = ("car", "motorcycle", "bus", "truck", "light")  # the order of the class outputs
VEHICLES = CLASSES[:4]


def crop_for(spots, frame_width: int, frame_height: int, scale: float) -> tuple[int, int]:
  """Top-left corner of the crop that holds the most spots, keeping the first spot inside."""
  width, height = INPUT_WIDTH * scale, INPUT_HEIGHT * scale
  anchor = spots[0]
  xs = [s.x for s in spots if abs(s.x - anchor.x) < .8 * width and abs(s.y - anchor.y) < .8 * height]
  ys = [s.y for s in spots if abs(s.x - anchor.x) < .8 * width and abs(s.y - anchor.y) < .8 * height]
  cx = min(max((min(xs) + max(xs)) / 2, anchor.x - .4 * width), anchor.x + .4 * width)
  cy = min(max((min(ys) + max(ys)) / 2, anchor.y - .4 * height), anchor.y + .4 * height)
  return (int(min(max(cx - width / 2, 0), max(0, frame_width - width))) & ~1,
          int(min(max(cy - height / 2, 0), max(0, frame_height - height))) & ~1)


class RoadDetector:
  def __init__(self, cv2, path: Path = MODEL):
    self.cv2 = cv2
    self.net = cv2.dnn.readNetFromONNX(str(path))
    grids, strides = [], []
    for stride in (8, 16, 32):
      ys, xs = np.mgrid[0:INPUT_HEIGHT // stride, 0:INPUT_WIDTH // stride]
      grids.append(np.stack((xs.ravel(), ys.ravel()), axis=1))
      strides.append(np.full((xs.size, 1), stride))
    self.grid, self.stride = np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

  def _detect(self, image: np.ndarray, columns: slice, threshold: float) -> list[tuple[int, float, float, float, float, float]]:
    self.net.setInput(np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32))
    output = self.net.forward()[0]
    if output.shape != (len(self.grid), 5 + len(CLASSES)) or not np.isfinite(output).all():
      raise ValueError("Unexpected road detector output")
    each = output[:, 4:5] * output[:, 5:][:, columns]
    scores = each.max(axis=1)
    kept = np.flatnonzero(scores > threshold)
    if not len(kept):
      return []
    center = (output[kept, :2] + self.grid[kept]) * self.stride[kept]
    size = np.exp(np.minimum(output[kept, 2:4], 6.)) * self.stride[kept]
    corners = np.concatenate((center - size / 2, size), axis=1)
    chosen = np.asarray(self.cv2.dnn.NMSBoxes(corners.tolist(), scores[kept].tolist(), threshold, .45)).reshape(-1)
    return [(int(each[kept[i]].argmax()), float(scores[kept[i]]), float(x), float(y), float(x + w), float(y + h))
            for i in chosen for x, y, w, h in (corners[i],)]

  def boxes(self, image: np.ndarray, threshold: float = THRESHOLD) -> list[tuple[float, float, float, float, float]]:
    """(score, x1, y1, x2, y2) of the lights in an INPUT_HEIGHT x INPUT_WIDTH BGR image."""
    return [box[1:] for box in self._detect(image, slice(len(VEHICLES), None), threshold)]

  def vehicles(self, image: np.ndarray, threshold: float = .35) -> list[tuple[str, float, float, float, float]]:
    """(kind, x1, y1, x2, y2) of the vehicles in the image."""
    return [(VEHICLES[kind], *corners) for kind, _, *corners in self._detect(image, slice(0, len(VEHICLES)), threshold)]
