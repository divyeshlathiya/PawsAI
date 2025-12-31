from PIL import Image
import os

input_dir = "pet_lora_dataset/images"
output_dir = "pet_lora_dataset/images_512"
os.makedirs(output_dir, exist_ok=True)

for img in os.listdir(input_dir):
    image = Image.open(os.path.join(input_dir, img)).convert("RGB")
    image = image.resize((512, 512))
    image.save(os.path.join(output_dir, img))

print("resized images completed...")