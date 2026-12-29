"""Load the base model, ControlNet and LCM-LoRA.

All three are pretrained. Nothing in this project trains a model.
"""
import numpy as np
import torch
from diffusers import ControlNetModel, LCMScheduler, StableDiffusionControlNetPipeline
from PIL import Image

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CONTROLNET = "lllyasviel/control_v11p_sd15_scribble"
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"

SIZE = 512       # SD 1.5's native image size
STEPS = 4        # few steps are enough because of the LCM-LoRA
GUIDANCE = 1.5   # how hard to push towards the prompt


def load_pipeline(offload=False):
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see an NVIDIA GPU. Install the CUDA build of torch.")

    # float16 stores each weight in 2 bytes instead of 4.
    controlnet = ControlNetModel.from_pretrained(CONTROLNET, dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASE,
        controlnet=controlnet,
        dtype=torch.float16,
        # The checker swaps flagged images for black ones, which would corrupt
        # the measurements. Reconsider before any public demo.
        safety_checker=None,
        requires_safety_checker=False,
    )
    # The scheduler and the LoRA go together: the LoRA lets the model jump close
    # to the final image, and LCMScheduler takes those jumps.
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(LCM_LORA)
    if offload:
        # Keeps each model in main memory and moves it to the GPU only while it
        # runs. Uses less GPU memory, but the moving takes time.
        pipe.enable_model_cpu_offload()
        return pipe
    return pipe.to("cuda")


def generate_image(pipe, sketch, prompt, seed, strength=1.0, steps=STEPS):
    """Turn a SIZE x SIZE greyscale uint8 sketch and a prompt into an image."""
    # A new generator every call. Reusing one would continue its random stream,
    # so the "same" seed would give a different image.
    generator = torch.Generator("cpu").manual_seed(seed)
    return pipe(
        prompt=prompt,
        image=Image.fromarray(np.asarray(sketch)).convert("RGB"),
        height=SIZE,
        width=SIZE,
        num_inference_steps=steps,
        guidance_scale=GUIDANCE,
        # Multiplies ControlNet's outputs. 0 means the sketch has no effect.
        # float() because the pipeline rejects integers.
        controlnet_conditioning_scale=float(strength),
        generator=generator,
    ).images[0]
