# yolox_nano_road.onnx

YOLOX-nano from <https://github.com/Megvii-BaseDetection/YOLOX>, release 0.1.1rc0 (`yolox_nano.onnx`, SHA-256
`c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`), Copyright (c) 2021-2022 Megvii Inc., licensed under
the Apache License 2.0 (`LICENSE`). It was trained on COCO.

Changes: the input is fixed to 224 x 416 and the class outputs are trimmed to the
COCO classes 2, 3, 5, 7 and 9: car, motorcycle, bus, truck and traffic light. The remaining
weights are unchanged, and the kept outputs are identical to the original model's.
