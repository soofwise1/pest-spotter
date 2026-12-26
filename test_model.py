# Measure how often the AI is right on photos it has never seen.
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from pest_model import make_model, prepare

# 1. Load your trained AI
saved = torch.load("pest_model.pt")
labels = saved["labels"]
model = make_model(len(labels))
model.load_state_dict(saved["model"])
model.eval()

# 2. Load the hidden test photos
photos = ImageFolder("photos/test", transform=prepare)
loader = DataLoader(photos, batch_size=32)

# 3. Count the right answers for each label
right = [0] * len(labels)
total = [0] * len(labels)
with torch.no_grad():
    for batch, answers in loader:
        guesses = model(batch).argmax(1)
        for guess, answer in zip(guesses.tolist(), answers.tolist()):
            total[answer] = total[answer] + 1
            if guess == answer:
                right[answer] = right[answer] + 1

# 4. Show the results
for i in range(len(labels)):
    print(labels[i], "-", right[i], "right out of", total[i])

accuracy = 100 * sum(right) / sum(total)
print("Overall:", round(accuracy, 1), "% right on", sum(total), "photos")
