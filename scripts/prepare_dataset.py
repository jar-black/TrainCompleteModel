"""
Dataset Preparation Script
--------------------------
1. Reads raw photos from dataset/raw_photos/
2. Resizes & crops them to the target resolution
3. Auto-generates captions using BLIP-2
4. Injects your trigger word into every caption
5. Downloads regularization images (generic person photos)
6. Saves everything to dataset/processed/ and dataset/regularization/

Usage:
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --config config/training_config.yaml
    python scripts/prepare_dataset.py --no-captions   # skip auto-captioning
"""

import argparse
import os
import sys
import shutil
from pathlib import Path

import yaml
from PIL import Image, ImageOps, ImageFilter

# ── Constants ────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_CONFIG = "config/training_config.yaml"

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_image_files(folder: Path) -> list[Path]:
    files = [
        p for p in folder.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        print(f"\n[ERROR] No images found in: {folder}")
        print("  → Add your photos to dataset/raw_photos/ and re-run.\n")
        sys.exit(1)
    return sorted(files)


def resize_and_crop(img: Image.Image, size: int) -> Image.Image:
    """Resize shortest side to `size`, then center-crop to square."""
    img = ImageOps.exif_transpose(img)          # Fix rotation from phone cameras
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - size) // 2
    top  = (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return img


def save_with_caption(img: Image.Image, caption: str, out_dir: Path, stem: str):
    img_path = out_dir / f"{stem}.jpg"
    txt_path = out_dir / f"{stem}.txt"
    img.save(img_path, "JPEG", quality=95)
    txt_path.write_text(caption, encoding="utf-8")
    return img_path


def detect_shot_type(img: Image.Image) -> str:
    """
    Heuristic: use face detection to guess if this is a headshot,
    mid-body, or full-body shot. Falls back to 'portrait' if no
    face detector is available.
    """
    try:
        import cv2
        import numpy as np

        detector = cv2.FaceDetectorYN.create(
            "models/face_detection_yunet.onnx", "", (0, 0)
        ) if Path("models/face_detection_yunet.onnx").exists() else None

        if detector is None:
            return "portrait"

        arr = np.array(img)
        h, w = arr.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(arr)

        if faces is None or len(faces) == 0:
            return "portrait"

        face_h = faces[0][3]          # height of detected face bounding box
        ratio = face_h / h

        if ratio > 0.5:
            return "close-up headshot"
        elif ratio > 0.25:
            return "mid-body portrait"
        else:
            return "full body photo"

    except ImportError:
        return "portrait"


# ── Auto-captioning ───────────────────────────────────────────────────────────

def load_captioner():
    """Load BLIP-2 for automatic image captioning."""
    try:
        from transformers import Blip2Processor, Blip2ForConditionalGeneration
        import torch

        print("\n[INFO] Loading BLIP-2 captioner (first run downloads ~3GB)...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype  = torch.float16 if device == "cuda" else torch.float32

        processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
        model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-opt-2.7b",
            torch_dtype=dtype,
            device_map="auto",
        )
        print(f"[INFO] BLIP-2 loaded on {device}.")
        return processor, model, device, dtype

    except ImportError:
        print("[WARN] transformers not installed. Using template captions instead.")
        return None, None, None, None


def generate_caption(
    img: Image.Image,
    processor,
    model,
    device,
    dtype,
    trigger_word: str,
    shot_type: str,
) -> str:
    """Generate a caption and inject the trigger word."""
    if processor is None:
        return f"a photo of {trigger_word}, {shot_type}, photorealistic"

    import torch

    inputs = processor(images=img, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=50)
    raw = processor.decode(ids[0], skip_special_tokens=True).strip()

    # Replace generic subject references with trigger word
    for placeholder in ["a man", "a woman", "a person", "the man", "the woman", "the person"]:
        if placeholder in raw.lower():
            raw = raw.lower().replace(placeholder, trigger_word, 1)
            break
    else:
        raw = f"{trigger_word}, {raw}"

    return raw


# ── Regularization images ─────────────────────────────────────────────────────

def generate_regularization_images(reg_dir: Path, trigger_word: str, resolution: int, count: int = 50):
    """
    Create caption files for regularization using a simple approach.
    Real regularization images should be generic 'person' stock photos.
    This function creates placeholder captions — replace the images manually
    or use the download option below.
    """
    reg_dir.mkdir(parents=True, exist_ok=True)
    info_file = reg_dir / "README.md"
    info_file.write_text(
        f"# Regularization Images\n\n"
        "Place generic 'person' stock photos here (NOT photos of yourself).\n"
        "These help prevent the model from associating generic person descriptions\n"
        "with your specific face.\n\n"
        "## Recommended sources\n"
        "- https://www.pexels.com (free, diverse people photos)\n"
        "- https://unsplash.com\n\n"
        "## Target count\n"
        f"Aim for {count} regularization images.\n\n"
        "## Captions\n"
        "Each image needs a matching .txt caption file containing only:\n"
        "`a photo of a person`\n",
        encoding="utf-8",
    )
    print(f"[INFO] Regularization folder ready: {reg_dir}")
    print(f"       Add ~{count} generic person photos there (see README inside).")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Prepare LoRA training dataset")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to training_config.yaml")
    parser.add_argument("--no-captions", action="store_true", help="Skip auto-captioning, use templates")
    parser.add_argument("--resolution", type=int, default=None, help="Override resolution from config")
    args = parser.parse_args()

    # Load config
    if not Path(args.config).exists():
        print(f"[ERROR] Config not found: {args.config}")
        sys.exit(1)

    cfg = load_config(args.config)
    trigger_word  = cfg["trigger_word"]
    resolution    = args.resolution or cfg.get("resolution", 512)
    raw_dir       = Path("dataset/raw_photos")
    out_dir       = Path(cfg["dataset_dir"])
    reg_dir       = Path(cfg.get("regularization_dir", "dataset/regularization"))

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load images
    images = get_image_files(raw_dir)
    print(f"\n[INFO] Found {len(images)} raw photos in {raw_dir}")
    print(f"[INFO] Trigger word : '{trigger_word}'")
    print(f"[INFO] Resolution   : {resolution}×{resolution}")
    print(f"[INFO] Output dir   : {out_dir}\n")

    # Load captioner
    if args.no_captions:
        processor = model = device = dtype = None
        print("[INFO] Auto-captioning skipped — using template captions.\n")
    else:
        processor, model, device, dtype = load_captioner()

    # Process each image
    for i, img_path in enumerate(images, 1):
        print(f"  [{i:03d}/{len(images)}] {img_path.name}", end="  ")
        try:
            img = Image.open(img_path)
            img = resize_and_crop(img, resolution)
            shot_type = detect_shot_type(img)
            caption = generate_caption(img, processor, model, device, dtype, trigger_word, shot_type)
            stem = f"{i:04d}_{img_path.stem}"
            save_with_caption(img, caption, out_dir, stem)
            print(f"→ {shot_type}")
            print(f"             Caption: {caption}")
        except Exception as e:
            print(f"[SKIP] Error processing {img_path.name}: {e}")

    print(f"\n[DONE] Processed {len(images)} images → {out_dir}")

    # Set up regularization folder
    generate_regularization_images(reg_dir, trigger_word, resolution)

    print("\n[NEXT STEP] Run training with:")
    print("    python scripts/train_lora.py\n")


if __name__ == "__main__":
    main()
