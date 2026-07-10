from diffusers import StableDiffusionPipeline
from diffusers import DPMSolverMultistepScheduler
import torch


pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,variant="fp16"
).to("cuda")
pipe.safety_checker=None
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
def generate_image(prompt: str):
    image = pipe(prompt,negative_prompt="blurry, low quality, distorted, bad anatomy, extra fingers, extra limbs",
                 num_inference_steps=50,guidance_scale=7.5,
                 height=640,   # You can try 768 if stable
                 width=640,
                 generator=torch.manual_seed(50)).images[0]
    path = "generated_image.png"
    image.save(path)
    return path