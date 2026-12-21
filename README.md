# GatePulse

GatePulse counts cars and motorcycles as they cross a virtual gate in a webcam feed or recorded video. It runs YOLOv8n ONNX inference on the CPU and displays track IDs, IN and OUT totals for each vehicle class, estimated occupancy, and a parking-full alert.

## Run locally

Use Python 3.10 or newer. From the repository root on Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The included two-class `best.onnx` takes a 640 × 640 model input. GatePulse uses a 640 × 480 preview for drawing the gate. Replace `gate.mp4` with the path to your recording.

```bash
python -m gatepulse --source gate.mp4 --model best.onnx --draw-line
```

Use `--line-x 320` in place of `--draw-line` for a fixed vertical gate. Add `--input-size 800 800` if your ONNX export uses an 800 × 800 input. For the COCO-pretrained baseline, place `yolov8n.onnx` in the repository root and use the COCO class mapping. [Pretrained ONNX download](https://huggingface.co/Kalray/yolov8/blob/9db90102a6903f95ec4a5d6a67517d8d4300654a/yolov8n.onnx)

```bash
python -m gatepulse --source gate.mp4 --model yolov8n.onnx --coco --draw-line
```

To combine your custom model with the 640 × 640 COCO model, use `--coco-assist`:

```bash
python -m gatepulse --source test-video.mp4 --model best.onnx \
  --coco-assist yolov8n.onnx --draw-line --output test-video-combined.mp4
```

Combined mode prefers pretrained car boxes and custom motorcycle boxes. It keeps vehicles detected by either model and removes overlapping duplicates and fragments before tracking. The custom model uses a minimum confidence of 0.50 in this mode. A higher `--confidence` applies to both models. Running two models takes more CPU time per frame.

Use `--source` with a webcam index or video path. Press **Q** or **Esc** to exit the window. Add `--headless` to run without a display and print the final totals, including totals by vehicle type. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

To save the bounding boxes, IDs, gate, and counters on an annotated MP4, use `--output counted.mp4`. For example:

```bash
python -m gatepulse --source gate.mp4 --model best.onnx --line-x 320 --headless --output counted.mp4
```

Use `--hide-gate` when you want the vehicle overlays and counters without the line and arrow. With `--draw-line`, the line stays visible during setup so you can position it and choose the entry side. Counting uses that gate after you confirm it.

```bash
python -m gatepulse --source test-video-extended.mp4 --model best.onnx \
  --coco-assist yolov8n.onnx --draw-line --hide-gate --output gatepulse-demo.mp4
```

On Linux, a virtual camera can occupy index `0`. If the webcam fails to open, run `ls -l /dev/v4l/by-id/` and check where the physical camera's `video-index0` link points. For example, if it points to `../../video1`, use `--source 1`.

### Draw the gate on the camera image

Use preview mode to place the gate without loading a model. Replace `1` with your webcam index or video path.

```bash
python -m gatepulse --source 1 --preview
```

Click both ends of the gate, then click the side an entering vehicle moves toward. The line can be vertical, horizontal, or diagonal. The **IN** arrow follows the cursor until you choose a side. Press **Enter** to accept the displayed arrow or right-click to undo the last endpoint. Press **R** to draw again in preview mode.

To draw the line and count vehicles in the same run, use `--draw-line` with a model:

```bash
python -m gatepulse --source 1 --model best.onnx --draw-line
```

Counting starts after you confirm the entry side and applies to crossings between the two endpoints. Set the line and direction each time you launch. For a fixed vertical gate, use `--line-x` and `--in-direction left` if entering vehicles move from right to left. Use `--deadband` to set the crossing tolerance in pixels.

## System architecture

![GatePulse architecture](docs/architecture.svg)

1. **Capture.** Read a frame with OpenCV and use a 640 × 480 preview for gate placement and tracking.
2. **Detect.** Letterbox the source frame to the ONNX input size while preserving its aspect ratio. Run CPU inference and map the boxes to the preview coordinates. Suppress overlapping detections and combine likely front or rear fragments with the main vehicle box before tracking.
3. **Track.** Compute the box centroids and match detections to tracks of the same class by Euclidean distance. Each track can match one detection per frame. Tracks survive short gaps in detection.
4. **Count and render.** Count a crossing when an ID moves from one side of the gate's tolerance band to the other. Each track ID counts once. The HUD displays `INSIDE = max(0, IN - OUT)` and shows **PARKING FULL** at or above capacity.

Counters start at zero when the program starts. Start with an empty lot for a meaningful occupancy estimate. A vehicle that reverses across the gate while retaining its ID counts only on its first crossing. Prolonged occlusion can cause a vehicle to receive a new ID. CPU throughput depends on the hardware and model input size.

## Development workflow

| Stage | Work | Deliverable |
| --- | --- | --- |
| 1. Data acquisition | Source labeled images or annotate footage from the gate. Split by recording to avoid putting adjacent frames in training and validation. | YOLO images and labels |
| 2. Model training | Train YOLOv8n on labeled car and motorcycle images and fine-tune the selected checkpoint. | `best.pt` |
| 3. CPU export | Export a static, raw-output ONNX detection model. | `best.onnx` |
| 4. Video ingestion | Capture a webcam or video file with OpenCV. | 640 × 480 frames |
| 5. Tracking and rules | Associate centroids across frames and evaluate gate crossings. | IN, OUT, and INSIDE totals |
| 6. Visualization | Draw boxes, IDs, the gate line, and status. | Live OpenCV HUD |

### Custom model training and results

The published `best.pt` and `best.onnx` come from the road-level fine-tuning run. It used **1,995 training images** from the Roboflow v2 split and two supplemental datasets. All three runs used 640 × 640 model inputs.

| Run | Training images | Validation images | Epochs | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original v1, trained from scratch | 827 | 236 | 50 | 0.841 | 0.525 |
| v2 multiview, trained from scratch | 1,846 | 527 | 60 | 0.886 | 0.602 |
| Road-level fine-tuning, published weights | 1,995 | 527 | 20 | 0.888 | 0.605 |

- [Dataset preparation, training settings, and export commands](docs/training.md)
- [Validation metrics by class and ONNX input and output shapes](docs/model-validation.md)

### CCTV fine-tuning and comparison

The CCTV follow-up has a prepared dataset of 2,679 training images and 50 validation images. The Colab notebook starts from the published `best.pt`, verifies the new 640 × 640 ONNX export in OpenCV, and can compare both models on the original parking-gate clip. The preparation script builds its input ZIPs locally from your Roboflow export and documented CCTV sources.

- [CCTV fine-tuning notebook](notebooks/gatepulse_cctv_finetune.ipynb)
- [Colab input preparation and source attribution](training/README.md)
- [Held-out gate comparison](docs/model-validation.md#held-out-parking-gate-clip)
