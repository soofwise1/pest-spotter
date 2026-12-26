# The app. Start it with:  py -m streamlit run app.py
import streamlit as st
import torch
from PIL import Image, ImageOps

from pest_model import make_model, prepare


# 1. Load your trained AI once and remember it
@st.cache_resource
def load_ai():
    saved = torch.load("pest_model.pt")
    model = make_model(len(saved["labels"]))
    model.load_state_dict(saved["model"])
    model.eval()
    return model, saved["labels"]


model, labels = load_ai()

# 2. Draw the page
st.title("Pest Spotter")
st.write("Upload a photo and the AI will guess which pest it shows.")
file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])

# 3. When there is a photo, ask the AI
if file is not None:
    photo = Image.open(file)
    photo = ImageOps.exif_transpose(photo).convert("RGB")  # turn phone photos upright
    st.image(photo, width=400)

    with torch.no_grad():
        scores = model(prepare(photo).unsqueeze(0))
    chances = scores.softmax(1)[0]  # turn scores into chances that add up to 1
    best = chances.argmax().item()
    chance = chances[best].item()

    # 4. Show the answer
    if chance < 0.5:
        st.warning("I'm not sure. Try a closer, clearer photo.")
    elif labels[best] == "not a listed pest":
        st.info("This doesn't look like a pest I know.")
    else:
        st.success(f"I think this is: {labels[best]} ({chance:.0%} sure)")
