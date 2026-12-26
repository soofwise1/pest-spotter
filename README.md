# Pest Spotter

Give it a photo of a household pest and it names what it thinks it sees. It knows 11 kinds: ants, bed bugs, cockroaches, flies, mosquitoes, rodents, silverfish, spiders, termites, ticks and wasps. It can also answer "not a listed pest", and it says when it isn't sure.

## Results

The model was right on **793 of 946 test photos (83.8%)**. It had never seen any of them, and they came from different photographers than the training photos.

| Label | Right | Test photos | Training photos |
| --- | ---: | ---: | ---: |
| Cockroach | 68 | 74 | 376 |
| Silverfish | 68 | 74 | 318 |
| Fly | 59 | 66 | 384 |
| Mosquito | 68 | 78 | 372 |
| Rodent | 55 | 64 | 386 |
| Spider | 65 | 76 | 374 |
| Tick | 81 | 95 | 355 |
| Wasp | 63 | 75 | 375 |
| Not a listed pest | 141 | 174 | 826 |
| Ant | 60 | 78 | 372 |
| Bed bug | 27 | 38 | 143 |
| Termite | 38 | 54 | 218 |

It is weakest on termites and bed bugs, which have the fewest training photos. Don't rely on it for health or safety decisions.

## How it works

1. The photo is shrunk to 224 by 224 pixels.
2. EfficientNet-B0, a model already trained on everyday images, describes the photo as 1,280 numbers. This part is locked, so training doesn't change it.
3. A new last layer, trained on 4,499 pest photos, turns those numbers into 12 scores.
4. The highest score is the answer. Below 50%, the app says it isn't sure.

Reusing a trained model and teaching it a new last layer is called transfer learning. It works with far fewer photos than training from nothing.

## Run it

You need Python 3. On Windows, use `py` in place of `python`.

```
python -m pip install -r requirements.txt
python get_photos.py
python train.py
python test_model.py
python -m streamlit run app.py
```

`get_photos.py` downloads about 600 MB and takes roughly 20 minutes. Results can vary slightly each time you train.

## Files

| File | What it does |
| --- | --- |
| `get_photos.py` | Downloads the photos listed in `pests.csv` |
| `pest_model.py` | Builds the model. The other files import it |
| `train.py` | Trains the last layer and saves `pest_model.pt` |
| `test_model.py` | Measures accuracy on the test photos |
| `app.py` | The page where you upload a photo |
| `identify.py` | A small example that uses the original model on a photo named `test.jpg` |
| `export_web.py` | Converts the trained model so it can run in a web browser |

## What's next

- Add more termite and bed bug photos, then compare the accuracy
- Connect a camera, so it can identify a pest when one appears

## How it was made

Claude, an AI assistant, wrote most of this code. The results above are from Claude's run of it.

The photos come from [iNaturalist](https://www.inaturalist.org) and belong to the people who took them, so they are not stored here. `pests.csv` gives the license and observation ID for each one.
