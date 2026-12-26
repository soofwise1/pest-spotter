# Guess what is in one photo, using a ready-made AI.
from PIL import Image
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# 1. Load the AI
weights = EfficientNet_B0_Weights.DEFAULT
model = efficientnet_b0(weights=weights)
model.eval()

# 2. Open the photo
photo = Image.open("test.jpg").convert("RGB")

# 3. Get the photo ready for the AI
prepare = weights.transforms()
batch = prepare(photo).unsqueeze(0)

# 4. Ask the AI
scores = model(batch)
best = scores.argmax().item()

# 5. Show the answer
names = weights.meta["categories"]
print("I think this is:", names[best])
