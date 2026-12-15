# Prepare the CCTV fine-tuning run

Open [the Colab notebook](../notebooks/gatepulse_cctv_finetune.ipynb) with a T4 runtime. If you already have `GatePulse-CCTV-finetune-dataset.zip` and `GatePulse-CCTV-run-inputs.zip`, upload them in the Colab Files pane and run the notebook. You can use the published `best.onnx` locally and `best.pt` as the training checkpoint.

## Build the Colab bundles locally

Bring your own Roboflow v2 YOLO export with `Car` at index 0 and `Motorcycle` at index 1. The GatePulse export is private. The preparation script uses all of v2 for training because the original export splits contain frames from the same recordings. The validation set comes from a separate CCTV collection.

```bash
python -m pip install -r requirements.txt pyyaml
python -m training.prepare_cctv \
  --roboflow GatePulse.v2-v2-multiview.yolov8.zip --fetch
```

`--fetch` retrieves any missing public footage and validation images from the sources below. If you have the clips locally, use `--footage` with a directory containing the numbered `agh-*.avi` or `agh-gate-*.mp4` files and `vntraffic-hanoi.mp4`. Use `--uvh` to point to an existing `GatePulse-elevated-side-uvh26.zip` instead of downloading the source images again.

Add `--holdout test-video.mp4` if you have the original parking-gate clip used in the benchmark. The script verifies the file against its recorded checksum. When the bundle includes that clip, the notebook compares both ONNX models at the same diagonal gate. Training and validation can run with only the dataset and checkpoints.

Both ZIPs are written to `datasets/cctv-colab/` by default. Upload them to Colab. The notebook downloads a results bundle with the new checkpoint, verified ONNX export, and validation metrics. If enabled, it also includes the gate comparison and both annotated videos.

## Footage sources

- The AGH Parking Database supplies the fixed parking-gate sequences used for vehicle and background crops. Cite Leszczuk, Janowski, Romaniak, Głowacz, and Mirek (2011), *Quality assessment for a licence plate recognition task based on a video streamed in limited networking conditions*. [AGH Parking Database](https://qoe.agh.edu.pl/parking-database/)
- The VnTraffic recordings in Le et al. (2026) come from HTV, Hanoi Radio and Television Station. GatePulse selected foreground crops and added Car and Motorcycle class labels to reviewed source boxes. [Vehicle Tracking Dataset](https://doi.org/10.5281/zenodo.18195750)
- The validation images and base boxes are from UVH-26-ST by AIM at IISc Bengaluru. GatePulse selected 50 images, converted selected categories to Car and Motorcycle, and normalized the coordinates. [UVH-26 dataset](https://huggingface.co/datasets/iisc-aim/UVH-26), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
