# GatePulse

GatePulse counts cars and motorcycles as they cross a virtual gate in a webcam feed or recorded video. It runs YOLOv8n ONNX inference on the CPU and displays track IDs, entries, exits, estimated occupancy, and a parking-full alert.

## Run locally

Use Python 3.10 or newer. From the repository root on Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Try the counter with a standard COCO-pretrained YOLOv8n ONNX model before training your own. If `yolov8n.onnx` is missing, export it in an environment with Ultralytics installed using the export command below with `model=yolov8n.pt`. You can also download the same 640 × 640 ONNX file used for the smoke test from the [Kalray model repository](https://huggingface.co/Kalray/yolov8/blob/9db90102a6903f95ec4a5d6a67517d8d4300654a/yolov8n.onnx). Model weights are excluded from Git.

```bash
python -m gatepulse --model yolov8n.onnx --coco --source 0 --line-x 320 --capacity 20
```

For a two-class custom export, place `best.onnx` in the repository root and run:

```bash
python -m gatepulse --source gate.mp4 --line-x 320 --capacity 20
```

Use `--source` with a webcam index or video path. Press **Q** or **Esc** to exit the window. Add `--headless` to run without a display and print the final totals, including totals by vehicle type. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

On Linux, a virtual camera can occupy index `0`. If the webcam fails to open, run `ls -l /dev/v4l/by-id/` and check where the physical camera's `video-index0` link points. For example, if it points to `../../video1`, use `--source 1`.

### Draw the gate on the camera image

Preview the camera and place a gate before training a model. Replace `1` with your webcam index or video path.

```bash
python -m gatepulse --source 1 --preview
```

Click both ends of the gate. The line can be vertical, horizontal, or diagonal. The arrow points in the **IN** direction. If it points the wrong way, relaunch with `--in-direction left`. Press **R** to draw again in preview mode.

To draw the line and count vehicles in the same run, use `--draw-line` with a model:

```bash
python -m gatepulse --source 1 --model yolov8n.onnx --coco --draw-line
```

When your custom `best.onnx` is ready, run `python -m gatepulse --source 1 --draw-line`. Counting starts after the second click and applies to crossings between the two endpoints. Draw the line again each time you launch. For a fixed vertical gate, use `--line-x` instead. Use `--deadband` to set the crossing tolerance in pixels.

## System architecture

![GatePulse architecture](docs/architecture.svg)

1. **Capture and resize.** Read a frame with OpenCV and resize it to 640 × 480.
2. **Detect.** Letterbox the frame to the ONNX input size, run CPU inference, suppress overlapping boxes per class, and map the car and motorcycle boxes back to frame coordinates.
3. **Track.** Compute the box centroids and match detections to tracks of the same class by Euclidean distance. Each track can match one detection per frame. Tracks survive short gaps in detection.
4. **Count and render.** Count a crossing when an ID moves from one side of the gate's tolerance band to the other. Each track ID counts once. The HUD displays `INSIDE = max(0, IN - OUT)` and shows **PARKING FULL** at or above capacity.

Counters start at zero when the program starts. Start with an empty lot for a meaningful occupancy estimate. A vehicle that reverses across the gate while retaining its ID counts only on its first crossing. Prolonged occlusion can cause a vehicle to receive a new ID. CPU throughput depends on the hardware and model input size.

## Development workflow

| Stage | Work | Deliverable |
| --- | --- | --- |
| 1. Data acquisition | Source labeled images or annotate footage from the gate. Split by recording to avoid putting adjacent frames in training and validation. | YOLO images and labels |
| 2. Model training | Fine-tune YOLOv8n with Ultralytics on a Colab GPU. | `best.pt` |
| 3. CPU export | Export a static, raw-output ONNX detection model. | `best.onnx` |
| 4. Video ingestion | Capture a webcam or video file with OpenCV. | 640 × 480 frames |
| 5. Tracking and rules | Associate centroids across frames and evaluate gate crossings. | IN, OUT, and INSIDE totals |
| 6. Visualization | Draw boxes, IDs, the gate line, and status. | Live OpenCV HUD |

### Train and export

Organize the training and validation images under `images/train` and `images/val`, with matching YOLO text labels under `labels/train` and `labels/val`. Use one normalized `class_id center_x center_y width height` row per vehicle box. Save a `data.yaml` with the dataset's absolute path and the class IDs expected by GatePulse:

```yaml
path: /content/gate-dataset
train: images/train
val: images/val
names:
  0: car
  1: motorcycle
```

If your source dataset uses another class order, remap the IDs in the label files to match the YAML before training.

In a GPU-enabled Colab runtime, run these commands in a terminal or prefix each command with `!` in a notebook cell:

```bash
pip install ultralytics onnx onnxslim
yolo detect train model=yolov8n.pt data=/content/gate-dataset/data.yaml imgsz=640 epochs=50 device=0 project=/content/gatepulse-runs name=gatepulse exist_ok=True
yolo export model=/content/gatepulse-runs/gatepulse/weights/best.pt format=onnx imgsz=640 opset=12 simplify=True dynamic=False nms=False
```

Copy the resulting `best.onnx` from the weights directory into the local repository. GatePulse expects a static, batch-one, FP32 YOLOv8 detection graph with raw class scores. If you export a different static resolution, pass it as `--input-size WIDTH HEIGHT`. See the [Ultralytics YOLOv8 model guide](https://docs.ultralytics.com/models/yolov8/) and [ONNX export options](https://docs.ultralytics.com/modes/export/).
