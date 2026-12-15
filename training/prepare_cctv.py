"""Build GatePulse's Colab input archives from a local Roboflow export."""

import argparse
from collections import Counter
from hashlib import new as new_hash
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZIP_DEFLATED, ZipFile
import csv
import io
import json
import shutil

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
DEFAULT_DATA = ROOT / "datasets"
CLASS_NAMES = ["Car", "Motorcycle"]
HOLDOUT_SHA256 = "085b794d0af37dfbcd8add9b6aa76b111dda6942561a6f7d689025c365e95b3a"
VN_ARCHIVE = "https://zenodo.org/records/18195750/files/Vehicle_Tracking.zip?download=1"
VN_MD5 = "a1a511436e55b8168928a6a278ae2ba7"


def checksum(path, algorithm="sha256"):
    digest = new_hash(algorithm)
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, target, allowed):
    if target.is_file():
        return target
    if not allowed:
        raise FileNotFoundError(f"Missing {target.name}. Supply the local source or enable --fetch.")
    print(f"Downloading {target.name}", flush=True)
    partial = target.with_suffix(target.suffix + ".partial")
    urlretrieve(url, partial)
    partial.replace(target)
    return target


def jpg(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Could not encode source image")
    return encoded.tobytes()


def footage_for(sample, args, cache):
    source = sample["source"]
    if source == "agh":
        recording = sample["recording"]
        for name in (f"agh-{recording}.avi", f"agh-gate-{recording}.mp4"):
            path = args.footage / name
            if path.is_file():
                return path
        return download(sample["url"], cache / f"agh-{recording}.avi", args.fetch)
    local = args.footage / "vntraffic-hanoi.mp4"
    if local.is_file():
        return local
    video = cache / local.name
    if not video.is_file():
        compressed = download(VN_ARCHIVE, cache / "Vehicle_Tracking.zip", args.fetch)
        if checksum(compressed, "md5") != VN_MD5:
            raise ValueError("The downloaded VnTraffic archive failed its source checksum")
        with ZipFile(compressed) as archive:
            with archive.open("VNTraffic/VNTraffic_Original-video.mp4") as src, video.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return video


def sample_image(sample, args, cache, uvh):
    if sample["source"] == "uvh26":
        if uvh is not None:
            return uvh.read(f"images/train/{sample['file']}")
        path = download(sample["url"], cache / Path(sample["url"]).name, args.fetch)
        raw = cv2.imread(str(path))
        if raw is None:
            raise ValueError(f"Cannot decode {path}")
        return jpg(cv2.resize(raw, (960, 540), interpolation=cv2.INTER_AREA))
    path = footage_for(sample, args, cache)
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, sample["frame"])
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f"Cannot read frame {sample['frame']} from {path}")
    if sample["crop"] is not None:
        x1, y1, x2, y2 = sample["crop"]
        if x2 > image.shape[1] or y2 > image.shape[0]:
            raise ValueError(f"Unexpected resolution for {path}")
        image = image[y1:y2, x1:x2]
    return jpg(image)


def write_pair(archive, counts, names, file, split, image, rows):
    stem = Path(file).stem
    if stem in names:
        raise ValueError(f"Repeated image stem {stem}")
    names.add(stem)
    labels = Counter()
    rows = [row for row in rows if row.strip()]
    for row in rows:
        category, x, y, w, h = row.split()
        x, y, w, h = map(float, (x, y, w, h))
        if (category not in {"0", "1"} or not all(0 <= n <= 1 for n in (x, y, w, h))
                or min(w, h) <= 0 or min(x - w/2, y - h/2, 1 - x - w/2, 1 - y - h/2) < -1e-5):
            raise ValueError(f"Invalid annotation in {file}: {row}")
        labels[CLASS_NAMES[int(category)]] += 1
    image_member = f"images/{split}/{file}"
    archive.writestr(image_member, image)
    archive.writestr(f"labels/{split}/{stem}.txt", "".join(f"{row}\n" for row in rows))
    counts[split].update(images=1, labels=1, backgrounds=int(not rows))
    counts[split].update(labels)
    return image_member


def pack_dataset(target, args, cache):
    stats = {split: Counter(dict(images=0, labels=0, backgrounds=0, Car=0, Motorcycle=0))
             for split in ("train", "val")}
    names = set()
    manifest = io.StringIO()
    rows = csv.writer(manifest)
    rows.writerow(["destination_image", "dataset", "source_member_or_frame", "crop_xyxy"])
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        with ZipFile(args.roboflow) as source:
            config = yaml.safe_load(source.read("data.yaml"))
            if config["names"] != CLASS_NAMES:
                raise ValueError(f"Expected Roboflow classes {CLASS_NAMES}, got {config['names']}")
            for member in sorted(source.namelist()):
                path = PurePosixPath(member)
                if (len(path.parts) != 3 or path.parts[1] != "images"
                        or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}):
                    continue
                original_split, _, leaf = path.parts
                label = source.read(f"{original_split}/labels/{path.stem}.txt").decode()
                pair = write_pair(archive, stats, names, leaf, "train", source.read(member), label.splitlines())
                rows.writerow([pair, "Roboflow v2", member, ""])
        uvh = ZipFile(args.uvh) if args.uvh is not None else None
        try:
            samples = json.loads((TRAINING / "cctv_samples.json").read_text())
            for sample in samples:
                split = "val" if sample["source"] == "uvh26" else "train"
                image = sample_image(sample, args, cache, uvh)
                pair = write_pair(archive, stats, names, sample["file"], split, image, sample["labels"])
                rows.writerow([pair, sample["source"], sample.get("url", sample.get("frame")), sample.get("crop")])
        finally:
            if uvh is not None:
                uvh.close()
        config = dict(train="images/train", val="images/val", names=dict(enumerate(CLASS_NAMES)))
        archive.writestr("data.yaml", yaml.safe_dump(config, sort_keys=False))
        archive.writestr("dataset-summary.json", json.dumps({"splits": stats}, indent=2))
        archive.writestr("provenance.csv", manifest.getvalue())
        archive.write(TRAINING / "cctv_samples.json", "provenance/cctv_samples.json")
        archive.write(TRAINING / "README.md", "provenance/README.md")
    print(json.dumps(stats, indent=2))


def pack_run_inputs(target, args):
    files = {
        "weights/best.pt": args.checkpoint,
        "weights/baseline.onnx": args.baseline,
        "evaluate_holdout.py": TRAINING / "evaluate_holdout.py",
        **{f"gatepulse/{path.name}": path for path in sorted((ROOT / "gatepulse").glob("*.py"))},
    }
    if args.holdout is not None:
        if checksum(args.holdout) != HOLDOUT_SHA256:
            raise ValueError("--holdout must be the original test-video.mp4 used for the fixed-gate comparison")
        files.update({
            "holdout/test-video.mp4": args.holdout,
            "holdout/holdout-reference.json": TRAINING / "holdout-reference.json",
            "holdout/baseline-summary.json": TRAINING / "baseline-summary.json",
        })
    with ZipFile(target, "w") as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("sha256.json", json.dumps({name: checksum(path) for name, path in files.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roboflow", type=Path, required=True, help="Private Roboflow v2 YOLO export ZIP")
    parser.add_argument("--footage", type=Path, default=DEFAULT_DATA / "parking-gate-footage")
    parser.add_argument("--uvh", type=Path, help="Optional local GatePulse-elevated-side-uvh26.zip")
    parser.add_argument("--fetch", action="store_true", help="Download missing public source clips and images")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "best.pt")
    parser.add_argument("--baseline", type=Path, default=ROOT / "best.onnx")
    parser.add_argument("--holdout", type=Path, help="Optional original test-video.mp4 for the fixed gate benchmark")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA / "cctv-colab")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = args.output_dir / "GatePulse-CCTV-finetune-dataset.zip"
    run_inputs = args.output_dir / "GatePulse-CCTV-run-inputs.zip"
    if dataset.exists() or run_inputs.exists():
        parser.error("choose an empty output directory for the Colab ZIP files")
    with TemporaryDirectory(dir=args.output_dir) as scratch:
        temporary = Path(scratch)
        pack_run_inputs(temporary / run_inputs.name, args)
        pack_dataset(temporary / dataset.name, args, temporary)
        (temporary / dataset.name).replace(dataset)
        (temporary / run_inputs.name).replace(run_inputs)
    print(dataset, run_inputs, sep="\n")


if __name__ == "__main__":
    main()
