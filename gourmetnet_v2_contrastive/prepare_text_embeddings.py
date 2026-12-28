import os

import clip
import torch


def get_class_names():
    """Returns the official list of 104 class names for FoodSeg103."""
    # This list is based on the ground truth provided by the user.
    names = [
        "background",
        "candy",
        "egg tart",
        "french fries",
        "chocolate",
        "biscuit",
        "popcorn",
        "pudding",
        "ice cream",
        "cheese butter",
        "cake",
        "wine",
        "milkshake",
        "coffee",
        "juice",
        "milk",
        "tea",
        "almond",
        "red beans",
        "cashew",
        "dried cranberries",
        "soy",
        "walnut",
        "peanut",
        "egg",
        "apple",
        "date",
        "apricot",
        "avocado",
        "banana",
        "strawberry",
        "cherry",
        "blueberry",
        "raspberry",
        "mango",
        "olives",
        "peach",
        "lemon",
        "pear",
        "fig",
        "pineapple",
        "grape",
        "kiwi",
        "melon",
        "orange",
        "watermelon",
        "steak",
        "pork",
        "chicken duck",
        "sausage",
        "fried meat",
        "lamb",
        "sauce",
        "crab",
        "fish",
        "shellfish",
        "shrimp",
        "soup",
        "bread",
        "corn",
        "hamburg",
        "pizza",
        "hanamaki baozi",
        "wonton dumplings",
        "pasta",
        "noodles",
        "rice",
        "pie",
        "tofu",
        "eggplant",
        "potato",
        "garlic",
        "cauliflower",
        "tomato",
        "kelp",
        "seaweed",
        "spring onion",
        "rape",
        "ginger",
        "okra",
        "lettuce",
        "pumpkin",
        "cucumber",
        "white radish",
        "carrot",
        "asparagus",
        "bamboo shoots",
        "broccoli",
        "celery stick",
        "cilantro mint",
        "snow peas",
        "cabbage",
        "bean sprouts",
        "onion",
        "pepper",
        "green beans",
        "French beans",
        "king oyster mushroom",
        "shiitake",
        "enoki mushroom",
        "oyster mushroom",
        "white button mushroom",
        "salad",
        "other ingredients",
    ]
    print(f"Using {len(names)} class names as per the provided list.")
    return names


def generate_and_save_embeddings(save_path="gourmetnet_v2_ppm/class_embeddings.pt"):
    """Generates text embeddings for the class names using CLIP and saves them to a file."""
    print("Initializing CLIP model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    print("CLIP model loaded.")

    class_names = get_class_names()

    prompt_template = "a photo of {}"
    prompts = [prompt_template.format(name) for name in class_names]
    prompts[0] = "a photo of background"  # A more neutral prompt for the background

    print(f"Generating embeddings for {len(prompts)} classes...")

    with torch.no_grad():
        text_inputs = clip.tokenize(prompts).to(device)
        text_features = model.encode_text(text_inputs)

    text_features /= text_features.norm(dim=-1, keepdim=True)
    text_features_cpu = text_features.cpu()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(text_features_cpu, save_path)

    print(f"Embeddings saved to {save_path}")
    print(f"Shape of saved embeddings: {text_features_cpu.shape}")
    assert text_features_cpu.shape == (104, 512)


if __name__ == "__main__":
    generate_and_save_embeddings()
