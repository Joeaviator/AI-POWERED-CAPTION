from huggingface_hub import InferenceClient
from config import API_KEY

# Initialize the official Hugging Face inference client
client = InferenceClient(token=API_KEY)

# Model name
model = "nlpconnect/vit-gpt2-image-captioning"

def generate_caption(image_path):
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    # Send image to model endpoint
    result = client.image_to_text(model=model, image=image_bytes)

    # The model returns a list with a generated_text key
    if isinstance(result, list) and "generated_text" in result[0]:
        return result[0]["generated_text"]
    return result

if __name__ == "__main__":
    image_path = "Lap.png"  # Change this to your image file
    caption = generate_caption(image_path)
    print("🖼️ Caption:", caption)