# Teach the AI your pests, using the photos in photos/train.
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder

from pest_model import make_model, prepare

# 1. Load the training photos. The folder names become the labels.
photos = ImageFolder("photos/train", transform=prepare)
loader = DataLoader(photos, batch_size=32)
print("Training photos:", len(photos))
print("Labels:", photos.classes)

model = make_model(len(photos.classes))
model.eval()

# 2. Let the locked part look at every photo once (this is the slow part).
#    It describes each photo with 1,280 numbers.
all_numbers = []
all_answers = []
with torch.no_grad():
    for batch, answers in loader:
        numbers = model.avgpool(model.features(batch)).flatten(1)
        all_numbers.append(numbers)
        all_answers.append(answers)
        print("Batches done:", len(all_numbers), "of", len(loader))

data = TensorDataset(torch.cat(all_numbers), torch.cat(all_answers))

# 3. Train the new last layer: guess, measure the mistake, adjust, repeat.
measure_mistake = nn.CrossEntropyLoss()
adjuster = torch.optim.Adam(model.classifier.parameters(), lr=0.001, weight_decay=0.0001)

for round_number in range(1, 21):
    total = 0
    for numbers, answers in DataLoader(data, batch_size=32, shuffle=True):
        guesses = model.classifier(numbers)
        mistake = measure_mistake(guesses, answers)

        adjuster.zero_grad()
        mistake.backward()
        adjuster.step()
        total = total + mistake.item() * len(answers)
    print("Round", round_number, "average mistake:", round(total / len(data), 3))

# 4. Save what it learned.
torch.save({"labels": photos.classes, "model": model.state_dict()}, "pest_model.pt")
print("Saved pest_model.pt")
