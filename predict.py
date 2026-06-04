"""Sage-T2I predictor for Replicate Cog deployment."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from PIL import Image
from cog import BasePredictor, Input, Path

from model.pipeline import SageT2IPipeline


class Predictor(BasePredictor):
    def setup(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "dit_best.pt")
        self.pipe = SageT2IPipeline(
            model_path=ckpt,
            device=self.device,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )

    def predict(
        self,
        prompt: str = Input(description="Text prompt for image generation"),
        guidance_scale: float = Input(description="Classifier-free guidance scale", default=5.0, ge=1.0, le=15.0),
        num_steps: int = Input(description="Number of diffusion steps", default=50, ge=10, le=100),
        seed: int = Input(description="Random seed (-1 for random)", default=-1),
        output_size: int = Input(description="Output resolution (pixels)", default=1024, choices=[256, 512, 1024]),
    ) -> Path:
        s = int(seed) if seed >= 0 else None
        img_array = self.pipe(
            prompt,
            num_steps=int(num_steps),
            cfg_scale=guidance_scale,
            seed=s,
            output_size=int(output_size),
        )
        img = Image.fromarray(img_array)
        out = Path(tempfile.mktemp(suffix=".png"))
        img.save(str(out))
        return out
