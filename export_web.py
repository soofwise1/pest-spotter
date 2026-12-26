# Turn your trained AI into a file that a web page can run.
# First run:  py -m pip install onnx onnxscript
# Then run:   py export_web.py   and copy model.bin into the demo folder.
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from pest_model import make_model

# 1. Load your trained AI, and make it answer with chances instead of scores
saved = torch.load("pest_model.pt")
model = make_model(len(saved["labels"]))
model.load_state_dict(saved["model"])
model = nn.Sequential(model, nn.Softmax(dim=1)).eval()

# 2. Save it in ONNX, a format that works outside Python
example = torch.zeros(1, 3, 224, 224)
torch.onnx.export(model, (example,), "model.onnx", input_names=["photo"],
                  output_names=["chances"], dynamo=True, external_data=False)

# 3. Store the numbers with half the digits, so the page loads faster
web = onnx.load("model.onnx")
casts = []
for item in web.graph.initializer:
    numbers = numpy_helper.to_array(item)
    if numbers.dtype == np.float32 and numbers.size > 100:
        name = item.name
        item.CopyFrom(numpy_helper.from_array(numbers.astype(np.float16), name + "_half"))
        casts.append(helper.make_node("Cast", [name + "_half"], [name], to=TensorProto.FLOAT))
for cast in reversed(casts):
    web.graph.node.insert(0, cast)

# 4. Keep the label names inside the file
info = web.metadata_props.add()
info.key, info.value = "labels", "|".join(saved["labels"])
onnx.save(web, "model.bin")
print("Saved model.bin with", len(saved["labels"]), "labels:", saved["labels"])
