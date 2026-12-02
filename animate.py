import time
import torch
from PIL import Image
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video

t0 = time.time()
print("loading pipeline...", flush=True)
pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float32,
)

image = Image.open("input.jpg").convert("RGB").resize((576, 1024))
print("image ready", image.size, flush=True)

generator = torch.manual_seed(42)
print("generating...", flush=True)
frames = pipe(
    image,
    width=576,
    height=1024,
    num_frames=25,
    decode_chunk_size=2,
    generator=generator,
    motion_bucket_id=180,
    fps=7,
    noise_aug_strength=0.02,
    num_inference_steps=25,
).frames[0]
print("frames:", len(frames), "elapsed", time.time() - t0, flush=True)

export_to_video(frames, "pilot-raw.mp4", fps=7)
print("saved pilot-raw.mp4", flush=True)
