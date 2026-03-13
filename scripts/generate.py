"""
Image Generation / Inference Script
-------------------------------------
Load your trained LoRA and generate images.

Usage:
    python scripts/generate.py --prompt "a photo of ohwx person on the beach"
    python scripts/generate.py --prompt "ohwx person in a suit" --steps 40 --count 4
    python scripts/generate.py --prompt "ohwx person" --negative "blurry, bad quality"
    python scripts/generate.py --batch config/test_prompts.txt
"""

import argparse
import torch
from pathlib import Path
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import PeftModel

DEFAULT_CONFIG    = "config/training_config.yaml"
DEFAULT_LORA_DIR  = "output/lora_weights"
DEFAULT_OUTPUT    = "output/generated"


def load_pipeline(base_model: str, lora_unet_dir: str, lora_te_dir: str = None) -> StableDiffusionPipeline:
    print(f"[INFO] Loading base model: {base_model}")
    pipeline = StableDiffusionPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        safety_checker=None,
    )

    # Faster scheduler
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)

    # Load LoRA weights
    lora_unet_path = Path(lora_unet_dir)
    if lora_unet_path.exists():
        print(f"[INFO] Loading UNet LoRA from: {lora_unet_path}")
        pipeline.unet = PeftModel.from_pretrained(pipeline.unet, str(lora_unet_path))
        pipeline.unet = pipeline.unet.merge_and_unload()   # Fuse LoRA into weights for faster inference
    else:
        # Try latest checkpoint folder
        ckpt_dirs = sorted(Path(DEFAULT_LORA_DIR).glob("checkpoint-epoch*"))
        if ckpt_dirs:
            latest = ckpt_dirs[-1] / "unet_lora"
            print(f"[INFO] Loading latest checkpoint: {latest}")
            pipeline.unet = PeftModel.from_pretrained(pipeline.unet, str(latest))
            pipeline.unet = pipeline.unet.merge_and_unload()
        else:
            print("[WARN] No LoRA weights found. Generating with base model only.")

    if lora_te_dir and Path(lora_te_dir).exists():
        print(f"[INFO] Loading text encoder LoRA from: {lora_te_dir}")
        pipeline.text_encoder = PeftModel.from_pretrained(pipeline.text_encoder, lora_te_dir)
        pipeline.text_encoder = pipeline.text_encoder.merge_and_unload()

    pipeline = pipeline.to("cuda" if torch.cuda.is_available() else "cpu")

    # Enable memory optimizations
    try:
        pipeline.enable_xformers_memory_efficient_attention()
        print("[INFO] xFormers attention enabled.")
    except Exception:
        pass

    return pipeline


def generate(pipeline, prompt: str, negative: str, steps: int, guidance: float,
             count: int, seed: int, width: int, height: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)

    print(f"\n[INFO] Generating {count} image(s)...")
    print(f"       Prompt  : {prompt}")
    print(f"       Negative: {negative}")
    print(f"       Steps   : {steps}  |  CFG: {guidance}  |  Seed: {seed}")

    images = pipeline(
        prompt,
        negative_prompt=negative,
        num_inference_steps=steps,
        guidance_scale=guidance,
        num_images_per_prompt=count,
        width=width,
        height=height,
        generator=generator,
    ).images

    saved = []
    for i, img in enumerate(images):
        safe_name = prompt[:40].replace(" ", "_").replace("/", "-")
        out_path = out_dir / f"{safe_name}_seed{seed}_s{i:02d}.jpg"
        img.save(out_path, "JPEG", quality=95)
        saved.append(out_path)
        print(f"  [Saved] {out_path}")

    return saved


def main():
    parser = argparse.ArgumentParser(description="Generate images with your trained LoRA")
    parser.add_argument("--prompt",   required=False, help="Text prompt")
    parser.add_argument("--negative", default="blurry, low quality, deformed, ugly, bad anatomy, watermark", help="Negative prompt")
    parser.add_argument("--lora",     default=DEFAULT_LORA_DIR, help="Path to LoRA weights folder")
    parser.add_argument("--steps",    type=int,   default=30,   help="Inference steps (20-50)")
    parser.add_argument("--guidance", type=float, default=7.5,  help="CFG scale (5-12)")
    parser.add_argument("--count",    type=int,   default=1,    help="Number of images to generate")
    parser.add_argument("--seed",     type=int,   default=42,   help="Random seed")
    parser.add_argument("--width",    type=int,   default=512,  help="Image width")
    parser.add_argument("--height",   type=int,   default=512,  help="Image height")
    parser.add_argument("--output",   default=DEFAULT_OUTPUT,   help="Output folder")
    parser.add_argument("--batch",    default=None, help="Text file with one prompt per line")
    parser.add_argument("--config",   default=DEFAULT_CONFIG,   help="Training config (for base model)")
    args = parser.parse_args()

    # Load base model name from config if available
    base_model = "runwayml/stable-diffusion-v1-5"
    if Path(args.config).exists():
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        base_model = cfg.get("base_model", base_model)

    lora_unet = str(Path(args.lora) / "unet_lora")
    lora_te   = str(Path(args.lora) / "text_encoder_lora")

    pipeline = load_pipeline(base_model, lora_unet, lora_te)

    out_dir = Path(args.output)

    if args.batch:
        prompts = Path(args.batch).read_text(encoding="utf-8").strip().splitlines()
        prompts = [p for p in prompts if p and not p.startswith("#")]
        print(f"[INFO] Batch mode: {len(prompts)} prompts")
        for i, prompt in enumerate(prompts):
            generate(pipeline, prompt, args.negative, args.steps, args.guidance,
                     args.count, args.seed + i, args.width, args.height, out_dir)
    elif args.prompt:
        generate(pipeline, args.prompt, args.negative, args.steps, args.guidance,
                 args.count, args.seed, args.width, args.height, out_dir)
    else:
        print("[ERROR] Provide --prompt or --batch. Example:")
        print('  python scripts/generate.py --prompt "a photo of ohwx person smiling"')


if __name__ == "__main__":
    main()
