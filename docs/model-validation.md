# Custom detector validation

GatePulse’s custom YOLOv8n model completed 50 epochs of training from random initialization on a Colab Tesla T4 in approximately 16 minutes. The figures below come from the saved training notebook.

## Dataset

| Split | Images | Background images | Car boxes | Motorcycle boxes |
| --- | ---: | ---: | ---: | ---: |
| Training | 827 | 6 | 12,837 | 12,178 |
| Validation | 236 | 3 | 3,660 | 3,471 |

## Detection results

The notebook evaluated the selected `best.pt` checkpoint on the 236-image validation split.

| Class | Labeled instances | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All classes (mAP) | 7,131 | 0.864 | 0.752 | 0.841 | 0.525 |
| Car | 3,660 | 0.894 | 0.792 | 0.875 | 0.594 |
| Motorcycle | 3,471 | 0.834 | 0.712 | 0.807 | 0.456 |

AP50 measures detection quality at an intersection-over-union threshold of 0.50. AP50–95 averages across thresholds from 0.50 to 0.95. The overall mAP averages the per-class AP. Motorcycle recall was lower than car recall on this split.

The notebook exported `best.onnx` from `best.pt` and verified that OpenCV could run a forward pass. The graph accepts a `(1, 3, 640, 640)` input and returns raw predictions with shape `(1, 6, 8400)`. The six channels contain four box coordinates and two class scores.

These metrics describe object detection on the validation images. Measuring the end-to-end counter requires comparing GatePulse’s IN and OUT events with a manual tally on a separate recording.
