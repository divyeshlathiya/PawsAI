import os
import pandas as pd

IMAGE_DIR = "images/"

data = []

cat_breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair",
    "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll",
    "Russian_Blue", "Siamese", "Sphynx"
]

for file in os.listdir(IMAGE_DIR):
    if not file.endswith(".jpg"):
        continue

    breed = "_".join(file.split("_")[:-1])

    if breed in cat_breeds:
        caption = f"a photo of an {breed.replace('_', ' ').lower()} cat"
    else:
        caption = f"a photo of a {breed.replace('_', ' ').lower()} dog"

    data.append({"image": file, "caption": caption})

df = pd.DataFrame(data)
df.to_csv("captions.csv", index=False)

print("captions.csv created with", len(df), "entries")
