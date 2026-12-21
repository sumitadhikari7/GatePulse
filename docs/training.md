# Train the GatePulse detector

This guide records the original GatePulse run, which trained a two-class YOLOv8n detector from random initialization. The validation report covers both that run and the later fine-tuning run that produced the published checkpoint. [Model validation](model-validation.md)

## Prepare the dataset

1. Extract frames from your recordings or start with still images. The notebook’s optional OpenCV sampler is configured to save one frame approximately every 0.8 seconds. Keep frames from each recording together when creating the training and validation splits.
2. Draw a box around each car and motorcycle. The training run used a Roboflow YOLOv8 export with `Car` at class ID `0` and `Motorcycle` at class ID `1`. Preserve the class IDs if you rename the classes.
3. Map the export’s `train/images` and `train/labels` folders to `images/train` and `labels/train`. Map `valid/images` and `valid/labels` to `images/val` and `labels/val`. The resulting layout is:

   ```text
   gate-dataset/
     images/train/
     images/val/
     labels/train/
     labels/val/
   ```

Each image must have a matching label file with the same filename stem. A blank label file marks a background image. Each nonblank row is `class_id center_x center_y width height` with coordinates normalized to the image dimensions. The notebook checks both splits for matching labels, valid boxes, and examples of both classes, then displays sample boxes with OpenCV so the annotations can be inspected.

Save `gatepulse-scratch.yaml` at the dataset root with the absolute path to your dataset. This example uses the Colab path from the run.

```yaml
path: /content/gate-dataset
train: images/train
val: images/val
names:
  0: car
  1: motorcycle
```

## Train, validate, and export

The recorded run used Ultralytics 8.4.231 on a Colab Tesla T4. It trained the YOLOv8n architecture for 50 epochs with a batch size of 8, 640 × 640 inputs, and seed 42. These terminal commands reproduce the notebook settings in a fresh Colab runtime. In a notebook cell, prefix each command with `!`.

```bash
pip install ultralytics==8.4.231 onnx onnxslim

yolo detect train model=yolov8n.yaml pretrained=False amp=False \
  data=/content/gate-dataset/gatepulse-scratch.yaml epochs=50 imgsz=640 batch=8 \
  device=0 seed=42 workers=2 project=/content/runs/gatepulse name=scratch

yolo detect val model=/content/runs/gatepulse/scratch/weights/best.pt \
  data=/content/gate-dataset/gatepulse-scratch.yaml imgsz=640 device=0

yolo export model=/content/runs/gatepulse/scratch/weights/best.pt format=onnx \
  imgsz=640 opset=12 simplify=True dynamic=False nms=False half=False device=cpu
```

Ultralytics can add a numbered suffix to the run directory if `scratch` already exists. Use the checkpoint path printed by your run in the validation and export commands.

The export produces a static, batch-one, FP32 graph. GatePulse handles non-maximum suppression in OpenCV. Copy `best.onnx` into the GatePulse repository root and use the [local run instructions](../README.md#run-locally).
