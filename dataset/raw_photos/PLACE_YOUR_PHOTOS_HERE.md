# Place Your Photos Here

Drop your personal photos into this folder before running the preparation script.

## Photo Requirements

### Quantity
- **Minimum:** 15 photos
- **Recommended:** 30–50 photos
- **Maximum useful:** ~100 (diminishing returns beyond this)

### Mix of Shot Types (Important!)
Use a combination of both headshots AND full body — the mix matters:

| Shot Type        | % of Dataset | Why |
|------------------|-------------|-----|
| Close headshots  | 40%         | Best for face learning |
| Mid-body (waist up) | 35%      | Face + upper body context |
| Full body        | 25%         | Pose and proportion learning |

> **Short answer:** Mostly headshots/mid-body, with some full body shots.
> Pure headshot-only datasets often cause the model to struggle generating
> your face correctly in full-body scenes.

### What Makes a Good Photo
- ✅ Clear, sharp focus on your face
- ✅ Good, even lighting (avoid harsh shadows)
- ✅ Varied backgrounds (indoor, outdoor, plain wall)
- ✅ Different expressions (neutral, smiling, serious)
- ✅ Different angles (front, 3/4 left, 3/4 right, slight side)
- ✅ Different lighting (daylight, indoor lamp, overcast)
- ✅ Different clothing/outfits
- ✅ Some with glasses if you wear them

### What to Avoid
- ❌ Blurry or low-resolution images
- ❌ Heavy filters or face-tuning apps
- ❌ Group photos (crop to just yourself first)
- ❌ Face mostly in shadow or overexposed
- ❌ Same pose/background repeated many times
- ❌ Images smaller than 512×512 pixels

### Supported Formats
JPG, JPEG, PNG, WEBP, BMP

---
After placing photos here, run:
```
python scripts/prepare_dataset.py
```
