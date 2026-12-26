# Shared code: builds the AI. train.py, test_model.py and app.py import from here.
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

weights = EfficientNet_B0_Weights.DEFAULT
prepare = weights.transforms()


def make_model(number_of_labels):
    # Start with the ready-made AI, which already understands shapes and textures.
    model = efficientnet_b0(weights=weights)

    # Lock what it already knows, so training doesn't change it.
    for number in model.parameters():
        number.requires_grad = False

    # Replace its last layer (1,000 everyday things) with a new one for our pests.
    model.classifier = nn.Linear(1280, number_of_labels)
    return model
