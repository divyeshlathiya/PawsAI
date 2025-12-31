import torch
import gradio as gr
from diffusers import StableDiffusionPipeline

MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_PATH = "./cat_dog_lora.safetensors"

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32
).to("cpu")

pipe.load_lora_weights(LORA_PATH)
pipe.fuse_lora()

def generate(prompt, steps, guidance):
    image = pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=guidance
    ).images[0]
    return image

with gr.Blocks(title="Pet Breed Generator (LoRA)") as demo:
    gr.Markdown("## 🐶🐱 Cat & Dog Breed Generator (LoRA)")

    prompt = gr.Textbox(
        label="Prompt",
        placeholder="a photo of a golden retriever dog"
    )

    steps = gr.Slider(20, 50, value=30, label="Steps")
    guidance = gr.Slider(5, 12, value=7.5, label="CFG Scale")

    output = gr.Image(label="Generated Image")

    btn = gr.Button("Generate")

    btn.click(
        fn=generate,
        inputs=[prompt, steps, guidance],
        outputs=output
    )

demo.launch(share=True)