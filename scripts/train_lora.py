"""
LoRA Training Script
--------------------
Fine-tunes Stable Diffusion 1.5 with LoRA using your prepared dataset.
Optimized for GTX 3060 12GB with fp16, gradient checkpointing, and 8-bit Adam.

Usage:
    python scripts/train_lora.py
    python scripts/train_lora.py --config config/training_config.yaml
    python scripts/train_lora.py --resume output/lora_weights/checkpoint-100
"""

import argparse
import math
import os
import random
from pathlib import Path

import yaml
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

try:
    from peft import LoraConfig, get_peft_model
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("[WARN] peft not installed. Install with: pip install peft")

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False
    print("[WARN] bitsandbytes not installed. Using AdamW instead of 8-bit Adam.")

# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = "config/training_config.yaml"

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

# ── Dataset ───────────────────────────────────────────────────────────────────

class PersonDataset(Dataset):
    """Loads processed images and their caption .txt files."""

    def __init__(self, data_dir: Path, tokenizer, resolution: int, flip: bool = True, dropout: float = 0.0):
        self.resolution = resolution
        self.tokenizer = tokenizer
        self.dropout = dropout

        pairs = []
        for img_path in sorted(data_dir.glob("*.jpg")):
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                pairs.append((img_path, txt_path.read_text(encoding="utf-8").strip()))
            else:
                pairs.append((img_path, ""))
        self.pairs = pairs

        aug_list = [transforms.ToTensor()]
        if flip:
            aug_list.insert(0, transforms.RandomHorizontalFlip())
        aug_list.append(transforms.Normalize([0.5], [0.5]))
        self.transform = transforms.Compose(aug_list)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, caption = self.pairs[idx]
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.resolution, self.resolution), Image.LANCZOS)
        pixel_values = self.transform(img)

        # Caption dropout
        if random.random() < self.dropout:
            caption = ""

        tokens = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {"pixel_values": pixel_values, "input_ids": tokens.input_ids.squeeze(0)}


class RegularizationDataset(Dataset):
    """Loads regularization (generic person) images."""

    def __init__(self, reg_dir: Path, tokenizer, resolution: int):
        self.resolution = resolution
        self.tokenizer = tokenizer

        pairs = []
        for img_path in sorted(reg_dir.glob("*.jpg")) or sorted(reg_dir.glob("*.png")):
            txt_path = img_path.with_suffix(".txt")
            caption = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else "a photo of a person"
            pairs.append((img_path, caption))
        self.pairs = pairs

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return max(len(self.pairs), 1)

    def __getitem__(self, idx):
        if not self.pairs:
            dummy = torch.zeros(3, self.resolution, self.resolution)
            return {"pixel_values": dummy, "input_ids": torch.zeros(77, dtype=torch.long)}

        img_path, caption = self.pairs[idx % len(self.pairs)]
        img = Image.open(img_path).convert("RGB").resize(
            (self.resolution, self.resolution), Image.LANCZOS
        )
        pixel_values = self.transform(img)
        tokens = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {"pixel_values": pixel_values, "input_ids": tokens.input_ids.squeeze(0)}


# ── SNR Weighting ─────────────────────────────────────────────────────────────

def compute_snr(noise_scheduler, timesteps):
    """Min-SNR loss weighting for more stable training."""
    alphas_cumprod = noise_scheduler.alphas_cumprod
    sqrt_alphas = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alphas / sqrt_one_minus) ** 2
    return snr


# ── Sample generation ─────────────────────────────────────────────────────────

def generate_samples(pipeline, prompts: list, out_dir: Path, epoch: int, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    for i, prompt in enumerate(prompts):
        image = pipeline(
            prompt,
            num_inference_steps=30,
            generator=generator,
            guidance_scale=7.5,
        ).images[0]
        image.save(out_dir / f"epoch{epoch:03d}_sample{i:02d}.jpg")
    print(f"  [Samples] Saved {len(prompts)} samples → {out_dir}")


# ── Main training loop ────────────────────────────────────────────────────────

def train(cfg: dict, resume_from: str = None):
    set_seed(cfg.get("seed", 42))

    accelerator = Accelerator(
        mixed_precision=cfg.get("mixed_precision", "fp16"),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        log_with="tensorboard",
        project_dir=cfg["output_dir"],
    )

    # ── Load models ──────────────────────────────────────────────────────────
    print(f"\n[INFO] Loading base model: {cfg['base_model']}")
    tokenizer = CLIPTokenizer.from_pretrained(cfg["base_model"], subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(cfg["base_model"], subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(cfg["base_model"], subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(cfg["base_model"], subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(cfg["base_model"], subfolder="scheduler")

    # Freeze VAE and text encoder (only train UNet LoRA)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    # ── Apply LoRA ────────────────────────────────────────────────────────────
    if not HAS_PEFT:
        raise RuntimeError("peft is required. Install with: pip install peft")

    lora_config = LoraConfig(
        r=cfg.get("lora_rank", 32),
        lora_alpha=cfg.get("lora_alpha", 32),
        target_modules=cfg.get("target_modules", ["to_k", "to_q", "to_v", "to_out.0"]),
        lora_dropout=0.0,
        bias="none",
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    # Optionally also train text encoder with LoRA
    text_encoder_lr = cfg.get("text_encoder_lr", 5e-5)
    if text_encoder_lr > 0:
        te_lora_config = LoraConfig(
            r=max(cfg.get("lora_rank", 32) // 2, 4),
            lora_alpha=cfg.get("lora_alpha", 32),
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        text_encoder.requires_grad_(False)
        text_encoder = get_peft_model(text_encoder, te_lora_config)

    # ── Gradient checkpointing ────────────────────────────────────────────────
    if cfg.get("gradient_checkpointing", True):
        unet.enable_gradient_checkpointing()

    # ── Optimizer ────────────────────────────────────────────────────────────
    params = list(filter(lambda p: p.requires_grad, unet.parameters()))
    if text_encoder_lr > 0:
        params += [{"params": filter(lambda p: p.requires_grad, text_encoder.parameters()),
                    "lr": text_encoder_lr}]

    if HAS_BNB and cfg.get("use_8bit_adam", True):
        optimizer = bnb.optim.AdamW8bit(params, lr=cfg.get("learning_rate", 1e-4))
        print("[INFO] Using 8-bit AdamW optimizer.")
    else:
        optimizer = torch.optim.AdamW(params, lr=cfg.get("learning_rate", 1e-4))

    # ── Datasets ──────────────────────────────────────────────────────────────
    resolution = cfg.get("resolution", 512)
    train_ds = PersonDataset(
        Path(cfg["dataset_dir"]),
        tokenizer,
        resolution,
        flip=cfg.get("random_flip", True),
        dropout=cfg.get("caption_dropout_rate", 0.1),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.get("train_batch_size", 1), shuffle=True)

    use_prior = cfg.get("prior_preservation", True)
    reg_loader = None
    if use_prior and Path(cfg.get("regularization_dir", "dataset/regularization")).exists():
        reg_ds = RegularizationDataset(
            Path(cfg["regularization_dir"]), tokenizer, resolution
        )
        if len(reg_ds.pairs) > 0:
            reg_loader = DataLoader(reg_ds, batch_size=cfg.get("train_batch_size", 1), shuffle=True)
            print(f"[INFO] Prior preservation enabled with {len(reg_ds.pairs)} reg images.")

    # ── LR Scheduler ─────────────────────────────────────────────────────────
    num_epochs = cfg.get("num_train_epochs", 25)
    num_steps  = math.ceil(len(train_loader) / cfg.get("gradient_accumulation_steps", 4)) * num_epochs

    lr_scheduler = get_scheduler(
        cfg.get("lr_scheduler", "cosine_with_restarts"),
        optimizer=optimizer,
        num_warmup_steps=cfg.get("lr_warmup_steps", 100),
        num_training_steps=num_steps,
        num_cycles=3,
    )

    # ── Accelerate prepare ────────────────────────────────────────────────────
    unet, text_encoder, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        unet, text_encoder, optimizer, train_loader, lr_scheduler
    )
    vae.to(accelerator.device, dtype=torch.float16)

    # ── Training ──────────────────────────────────────────────────────────────
    print(f"\n[INFO] Starting training for {num_epochs} epochs ({num_steps} steps)")
    global_step = 0
    min_snr_gamma = cfg.get("min_snr_gamma", 5)
    prior_loss_weight = cfg.get("prior_loss_weight", 1.0)
    save_every = cfg.get("save_every_n_epochs", 5)
    sample_every = cfg.get("generate_samples_every_n_epochs", 5)

    reg_iter = iter(reg_loader) if reg_loader else None

    for epoch in range(num_epochs):
        unet.train()
        if text_encoder_lr > 0:
            text_encoder.train()

        epoch_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for step, batch in enumerate(progress):
            with accelerator.accumulate(unet):
                # Encode images to latent space
                latents = vae.encode(batch["pixel_values"].to(dtype=torch.float16)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                # Sample noise and timesteps
                noise = torch.randn_like(latents)
                if cfg.get("noise_offset", 0) > 0:
                    noise += cfg["noise_offset"] * torch.randn(
                        latents.shape[0], latents.shape[1], 1, 1, device=latents.device
                    )
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Text conditioning
                encoder_hidden_states = text_encoder(batch["input_ids"])[0]

                # Predict noise
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                # Compute target
                target = noise if noise_scheduler.config.prediction_type == "epsilon" else noise_scheduler.get_velocity(latents, noise, timesteps)

                # Min-SNR loss weighting
                if min_snr_gamma > 0:
                    snr = compute_snr(noise_scheduler, timesteps)
                    msnr_weights = torch.clamp(snr, max=min_snr_gamma) / snr
                    loss = (F.mse_loss(model_pred.float(), target.float(), reduction="none").mean(dim=[1,2,3]) * msnr_weights).mean()
                else:
                    loss = F.mse_loss(model_pred.float(), target.float())

                # Prior preservation loss
                if reg_iter is not None:
                    try:
                        reg_batch = next(reg_iter)
                    except StopIteration:
                        reg_iter = iter(reg_loader)
                        reg_batch = next(reg_iter)

                    reg_latents = vae.encode(reg_batch["pixel_values"].to(dtype=torch.float16)).latent_dist.sample()
                    reg_latents = reg_latents * vae.config.scaling_factor
                    reg_noise = torch.randn_like(reg_latents)
                    reg_ts = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=reg_latents.device)
                    reg_noisy = noise_scheduler.add_noise(reg_latents, reg_noise, reg_ts)
                    reg_enc = text_encoder(reg_batch["input_ids"])[0]
                    reg_pred = unet(reg_noisy, reg_ts, reg_enc).sample
                    reg_target = reg_noise if noise_scheduler.config.prediction_type == "epsilon" else noise_scheduler.get_velocity(reg_latents, reg_noise, reg_ts)
                    prior_loss = F.mse_loss(reg_pred.float(), reg_target.float())
                    loss = loss + prior_loss_weight * prior_loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            epoch_loss += loss.detach().item()
            global_step += 1
            progress.set_postfix(loss=f"{loss.detach().item():.4f}", lr=f"{lr_scheduler.get_last_lr()[0]:.2e}")

        avg_loss = epoch_loss / len(train_loader)
        print(f"\n  Epoch {epoch+1} complete | avg loss: {avg_loss:.4f}")

        # ── Save checkpoint ───────────────────────────────────────────────────
        if (epoch + 1) % save_every == 0 or (epoch + 1) == num_epochs:
            ckpt_dir = Path(cfg["output_dir"]) / f"checkpoint-epoch{epoch+1:03d}"
            accelerator.unwrap_model(unet).save_pretrained(ckpt_dir / "unet_lora")
            if text_encoder_lr > 0:
                accelerator.unwrap_model(text_encoder).save_pretrained(ckpt_dir / "text_encoder_lora")
            print(f"  [Checkpoint] Saved → {ckpt_dir}")

        # ── Sample images ─────────────────────────────────────────────────────
        if (epoch + 1) % sample_every == 0:
            unet.eval()
            pipeline = StableDiffusionPipeline.from_pretrained(
                cfg["base_model"],
                unet=accelerator.unwrap_model(unet),
                text_encoder=accelerator.unwrap_model(text_encoder),
                torch_dtype=torch.float16,
            ).to(accelerator.device)
            pipeline.safety_checker = None
            generate_samples(
                pipeline,
                cfg.get("sample_prompts", [f"a photo of {cfg['trigger_word']}"]),
                Path(cfg.get("sample_output_dir", "output/samples")),
                epoch + 1,
                cfg.get("seed", 42),
            )
            del pipeline
            torch.cuda.empty_cache()

    print(f"\n[DONE] Training complete. Weights saved to: {cfg['output_dir']}")
    print(f"\n[NEXT STEP] Test your model:")
    print("    python scripts/generate.py --prompt \"a photo of ohwx person on the beach\"\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"[ERROR] Config not found: {args.config}")
        raise SystemExit(1)

    cfg = load_config(args.config)
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    train(cfg, resume_from=args.resume)
