# Stable Diffusion LoRA — Personal Face Training

Train a Stable Diffusion LoRA on your own face/person using a GTX 3060 12GB.

---

## Project Structure

```
TrainCompleteModel/
│
├── dataset/
│   ├── raw_photos/              ← 📸 PUT YOUR PHOTOS HERE
│   │   └── PLACE_YOUR_PHOTOS_HERE.md
│   ├── processed/               ← Auto-generated (resized + captioned)
│   └── regularization/          ← Generic person photos (see below)
│
├── output/
│   ├── lora_weights/            ← Saved LoRA checkpoints
│   └── samples/                 ← Sample images generated during training
│
├── scripts/
│   ├── prepare_dataset.py       ← Step 1: Resize & auto-caption your photos
│   ├── train_lora.py            ← Step 2: Train the LoRA
│   └── generate.py              ← Step 3: Generate images with your model
│
├── config/
│   └── training_config.yaml     ← All training settings
│
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your photos
Drop your photos into:
```
dataset/raw_photos/
```
See the guide inside that folder for what photos work best.

### 3. Prepare the dataset
```bash
python scripts/prepare_dataset.py
```
This will:
- Resize all photos to 512×512
- Auto-generate captions using BLIP-2
- Inject your trigger word into every caption

### 4. Add regularization images (recommended)
Add 30–50 generic person photos (NOT yourself) to:
```
dataset/regularization/
```
Each image needs a matching `.txt` file containing: `a photo of a person`

Free sources: [Pexels](https://www.pexels.com) · [Unsplash](https://unsplash.com)

### 5. Train
```bash
python scripts/train_lora.py
```

### 6. Generate images
```bash
python scripts/generate.py --prompt "a photo of ohwx person on the beach"
python scripts/generate.py --prompt "ohwx person in a suit, professional headshot" --count 4
```

---

## Photo Guide

### How many photos?
| Amount | Result |
|--------|--------|
| 15–20  | Basic face likeness |
| 30–50  | Good quality, recommended |
| 50–100 | Excellent detail |

### What mix of shots?

| Shot Type | Recommended % | Why |
|-----------|--------------|-----|
| Close headshot (face fills frame) | ~40% | Best for learning facial features |
| Mid-body (waist up) | ~35% | Face + upper body context |
| Full body | ~25% | Pose and proportion |

> **Use mostly headshots and mid-body shots.**
> A pure headshot-only dataset makes the model struggle when you
> prompt for full-body or scene images.

### Photo checklist
- [ ] Sharp focus on your face
- [ ] Variety of angles (front, 3/4 left, 3/4 right)
- [ ] Variety of lighting (daylight, indoor, overcast)
- [ ] Variety of expressions (neutral, smiling, serious)
- [ ] Different backgrounds (indoor, outdoor, plain)
- [ ] Different outfits
- [ ] Include glasses if you regularly wear them
- [ ] No heavy filters or face-tuning
- [ ] No group photos (crop to just yourself)
- [ ] Minimum 512×512 pixels per image

---

## Using Your Model

After training, use your trigger word in prompts:

```
a photo of ohwx person smiling, natural lighting
ohwx person wearing a suit, professional headshot, bokeh background
ohwx person sitting in a park, candid photography, golden hour
digital painting of ohwx person as a medieval knight
```

### Combining with other tools

| Tool | Command |
|------|---------|
| Generate batch | `python scripts/generate.py --batch prompts.txt` |
| ControlNet (pose) | Use with AUTOMATIC1111 or ComfyUI |
| AnimateDiff | Animate your generated face |
| Face swap inpaint | Replace a face in existing image |

---

## Configuration

Edit `config/training_config.yaml` to adjust:

| Setting | Default | Notes |
|---------|---------|-------|
| `trigger_word` | `ohwx person` | Change to any unique word |
| `lora_rank` | 32 | Higher = more expressive |
| `num_train_epochs` | 25 | Increase for small datasets |
| `learning_rate` | 1e-4 | Lower if overfitting |
| `resolution` | 512 | 768 for higher quality (needs more VRAM) |

---

## Estimated Training Times (GTX 3060 12GB)

| Dataset Size | Epochs | Estimated Time |
|-------------|--------|---------------|
| 20 images   | 25     | ~1.5 hours |
| 50 images   | 25     | ~3–4 hours |
| 100 images  | 25     | ~6–8 hours |

---

## Ethical Use

- Only train on yourself or people who have given explicit consent
- Do not generate content of real people without their permission
- Do not use for deceptive, harmful, or illegal purposes
- Review local laws regarding synthetic media before sharing outputs
