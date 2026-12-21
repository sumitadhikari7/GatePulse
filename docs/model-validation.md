# Custom detector validation

The figures below come from the saved training notebooks. The published weights are from the road-level fine-tuning run used in the gate comparison.

## Original v1 run

GatePulse’s original custom YOLOv8n model completed 50 epochs of training from random initialization on a Colab Tesla T4 in approximately 16 minutes.

| Split | Images | Background images | Car boxes | Motorcycle boxes |
| --- | ---: | ---: | ---: | ---: |
| Training | 827 | 6 | 12,837 | 12,178 |
| Validation | 236 | 3 | 3,660 | 3,471 |

The notebook evaluated the original checkpoint on the 236-image validation split.

| Class | Labeled instances | Precision | Recall | AP50 | AP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All classes (mAP) | 7,131 | 0.864 | 0.752 | 0.841 | 0.525 |
| Car | 3,660 | 0.894 | 0.792 | 0.875 | 0.594 |
| Motorcycle | 3,471 | 0.834 | 0.712 | 0.807 | 0.456 |

AP50 measures detection quality at an intersection-over-union threshold of 0.50. AP50–95 averages across thresholds from 0.50 to 0.95. The overall mAP averages the per-class AP. Motorcycle recall was lower than car recall on this split.

## Published road-level checkpoint

The v2 model trained from random initialization for 60 epochs on 1,846 Roboflow v2 training images. The road-level run started from that checkpoint and fine-tuned for 20 epochs on 1,995 images. It used the same 1,846 Roboflow v2 images plus 103 internet-view images and 46 road-level supplement images. Both runs evaluated on the same 527-image Roboflow v2 validation split.

| Class | v2 AP50 | Road-level AP50 | v2 AP50–95 | Road-level AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| All classes (mAP) | 0.886 | 0.888 | 0.602 | 0.605 |
| Car | 0.910 | 0.911 | 0.677 | 0.681 |
| Motorcycle | 0.861 | 0.864 | 0.527 | 0.530 |

The road-level notebook exported the published `best.onnx` from `best.pt` and verified an OpenCV forward pass. The graph accepts `(1, 3, 640, 640)` and outputs `(1, 6, 8400)`. The six channels contain four box coordinates and two class scores.

## Held-out parking-gate clip

The CPU runs used the same 243-frame clip, diagonal gate, and entry direction. The reference crossings and ten white-car boxes were checked visually. A white-car box matched at IoU 0.50 or higher.

| Detector | Motorcycle IN | Motorcycle OUT | Car OUT | White-car boxes matched |
| --- | ---: | ---: | ---: | ---: |
| Manual reference | 1 | 2 | 1 | 10 |
| Custom YOLOv8n | 1 | 2 | 0 | 5 |
| Pretrained YOLOv8n | 1 | 0 | 1 | 10 |
| Combined detector | 1 | 2 | 1 | 10 |

The combined result uses the published custom ONNX weights with the pretrained COCO model. These counts characterize one camera clip. The CCTV notebook provides a separate route to train and evaluate a new checkpoint. [Reference annotations](../training/holdout-reference.json)
