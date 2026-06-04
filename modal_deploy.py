"""Sage-T2I Modal deployment — serverless GPU inference.
Deploy:  cd sage-t2i && modal deploy modal_deploy.py
Serve:   modal serve modal_deploy.py
Requires: pip install modal && modal setup
"""
import io, base64, os, sys, math, json
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware

import modal

# ── Model code (self-contained for Modal deployment) ──────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL


class DiTConfig:
    in_channels: int = 4
    hidden_size: int = 384
    num_layers: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    patch_size: int = 2
    image_size: int = 128
    context_dim: int = 768

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, freq_embed_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_embed_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.freq_embed_size = freq_embed_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.freq_embed_size)
        return self.mlp(t_freq)


class CaptionEmbedder(nn.Module):
    def __init__(self, in_channels, hidden_size):
        super().__init__()
        self.linear = nn.Linear(in_channels, hidden_size, bias=True)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.linear(x))


class SelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class CrossAttention(nn.Module):
    def __init__(self, hidden_size, context_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q = nn.Linear(hidden_size, hidden_size, bias=True)
        self.k = nn.Linear(context_dim, hidden_size, bias=True)
        self.v = nn.Linear(context_dim, hidden_size, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x, context):
        B, N, C = x.shape
        _, M, _ = context.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(context).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context).reshape(B, M, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class FeedForward(nn.Module):
    def __init__(self, hidden_size, mlp_ratio=4.0):
        super().__init__()
        hidden = int(hidden_size * mlp_ratio)
        self.fc1 = nn.Linear(hidden_size, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, hidden_size, bias=True)
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, context_dim, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.self_attn = SelfAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CrossAttention(hidden_size, context_dim, num_heads)
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(hidden_size, mlp_ratio)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, context):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + self.cross_attn(self.norm2(x), context)
        x = x + gate_mlp.unsqueeze(1) * self.ff(modulate(self.norm3(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, in_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * in_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class DiT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.in_channels = config.in_channels
        self.hidden_size = config.hidden_size
        self.patch_size = config.patch_size
        self.num_heads = config.num_heads

        self.x_embedder = nn.Linear(config.patch_size * config.patch_size * config.in_channels, config.hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(config.hidden_size)
        self.c_embedder = CaptionEmbedder(config.context_dim, config.hidden_size)
        latent_size = config.image_size // 8
        num_patches = (latent_size // config.patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, config.hidden_size), requires_grad=True)

        self.blocks = nn.ModuleList([
            DiTBlock(config.hidden_size, config.num_heads, config.context_dim, config.mlp_ratio)
            for _ in range(config.num_layers)
        ])
        self.final_layer = FinalLayer(config.hidden_size, config.patch_size, config.in_channels)
        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.x_embedder.weight, std=0.02)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.c_embedder.linear.weight, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, context):
        B, C, H, W = x.shape
        x = x.reshape(B, C, H // self.patch_size, self.patch_size, W // self.patch_size, self.patch_size)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * self.patch_size * self.patch_size)
        x = self.x_embedder(x) + self.pos_embed
        t_emb = self.t_embedder(t)
        c_emb = self.c_embedder(context).mean(dim=1)
        c = t_emb + c_emb
        for block in self.blocks:
            x = block(x, c, context)
        x = self.final_layer(x, c)
        x = x.reshape(B, H // self.patch_size, W // self.patch_size, self.patch_size, self.patch_size, self.in_channels)
        x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, self.in_channels, H, W)
        return x


class SageT2IPipeline:
    def __init__(self, model_path=None, device="cpu", dtype=torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        self.config = DiTConfig(hidden_size=384, num_layers=12, num_heads=6, image_size=128)

        self.vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(self.device)
        self.vae.eval()

        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=dtype).to(self.device)
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
        self.text_encoder.eval()

        self.dit = DiT(self.config).to(self.device, dtype=dtype)
        if model_path:
            sd = torch.load(model_path, map_location=self.device, weights_only=True)
            self.dit.load_state_dict(sd)
        self.dit.eval()

        self.base_latent_size = self.config.image_size // 8
        self.base_pos_embed = self.dit.pos_embed.data.clone()

    def _interpolate_pos_embed(self, new_latent_size):
        old_size = self.base_latent_size
        old_patches = old_size // self.dit.patch_size
        new_patches = new_latent_size // self.dit.patch_size
        if new_latent_size == old_size:
            self.dit.pos_embed.data.copy_(self.base_pos_embed)
            return
        if self.dit.pos_embed.shape[1] == new_patches * new_patches:
            return
        pe = self.base_pos_embed.float()
        pe = pe.reshape(1, old_patches, old_patches, -1).permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(new_patches, new_patches), mode="bicubic", align_corners=False)
        pe = pe.permute(0, 2, 3, 1).reshape(1, new_patches * new_patches, -1)
        self.dit._parameters["pos_embed"] = nn.Parameter(pe.to(self.dtype))

    @torch.no_grad()
    def __call__(self, prompt, num_steps=50, cfg_scale=4.0, seed=None, output_size=1024):
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        tokens = self.tokenizer(prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        text_emb = self.text_encoder(tokens.input_ids.to(self.device))[0]

        latent_size = output_size // 8
        self._interpolate_pos_embed(latent_size)
        latents = torch.randn(1, self.config.in_channels, latent_size, latent_size,
                              device=self.device, dtype=self.dtype)

        timesteps = torch.linspace(1.0, 0.0, num_steps, device=self.device, dtype=self.dtype)
        dt = 1.0 / num_steps
        text_emb = text_emb.to(dtype=self.dtype)

        for i, t in enumerate(timesteps):
            t_batch = t.expand(1)
            pred = self.dit(latents, t_batch, text_emb)

            if cfg_scale > 1.0:
                null_emb = torch.zeros_like(text_emb)
                pred_uncond = self.dit(latents, t_batch, null_emb)
                pred = pred_uncond + cfg_scale * (pred - pred_uncond)

            latents = latents + dt * pred

        latents = latents / 0.18215
        image = self.vae.decode(latents).sample
        image = (image.clamp(-1, 1) + 1) / 2
        image = image.cpu().permute(0, 2, 3, 1).numpy()
        image = (image * 255).clip(0, 255).astype(np.uint8)
        return image[0]


# ── Modal App ─────────────────────────────────────────────────────────────

image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .pip_install(
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.30.0",
        "diffusers>=0.20.0",
        "numpy>=1.24.0",
        "Pillow>=10.0.0",
        "huggingface_hub>=0.20.0",
        "fastapi>=0.100.0",
    )
)

app = modal.App("sage-t2i")


@app.cls(
    gpu="T4",
    image=image,
    scaledown_window=600,
    timeout=600,
    secrets=[],
)
class SageT2I:
    def __init__(self):
        print("Downloading checkpoint from HF Hub...")
        ckpt_path = hf_hub_download(
            repo_id="itriedcoding/sage-t2i",
            filename="checkpoints/dit_best.pt",
            local_dir="/cache",
            local_dir_use_symlinks=False,
        )
        print(f"Checkpoint at {ckpt_path}")

        self.device = "cuda"
        self.dtype = torch.float32
        print("Loading Sage-T2I pipeline...")
        self.pipe = SageT2IPipeline(
            model_path=ckpt_path,
            device=self.device,
            dtype=self.dtype,
        )
        total = sum(p.numel() for p in self.pipe.dit.parameters())
        print(f"DiT loaded: {total:,} params ({total/1e9:.2f}B)")

    @modal.fastapi_endpoint(method="POST", label="generate")
    async def generate(self, body: dict):
        prompt = body.get("prompt", "a cat")
        guidance = float(body.get("guidance_scale", 5.0))
        steps = int(body.get("num_steps", 50))
        res = int(body.get("output_res", 1024))
        seed = int(body.get("seed", -1))

        img_array = self.pipe(
            prompt,
            num_steps=steps,
            cfg_scale=guidance,
            seed=seed if seed >= 0 else None,
            output_size=res,
        )
        img = Image.fromarray(img_array)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        results = [{"image": f"data:image/png;base64,{b64}", "caption": f"{res}x{res}"}]

        if res < 1024:
            img_4k = img.resize((3840, 3840), Image.LANCZOS)
            buf2 = io.BytesIO()
            img_4k.save(buf2, format="PNG")
            b64_4k = base64.b64encode(buf2.getvalue()).decode()
            results.append({
                "image": f"data:image/png;base64,{b64_4k}",
                "caption": "4K Upscale (3840x3840)",
            })

        return {"images": results}

    @modal.fastapi_endpoint(method="GET", label="health")
    async def health(self):
        return {"status": "ok", "model": "sage-t2i", "params": "43M"}
