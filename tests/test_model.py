import json
from pathlib import Path

import pytest

pytest.importorskip("tensorflow")

# Run the notebook's own imports and model class, not its training cells
nb = {}
path = Path(__file__).parents[1] / "mnist_number_classification_dataset.ipynb"
for cell in json.loads(path.read_text())["cells"]:
    source = "".join(cell["source"])
    if cell["cell_type"] == "code" and source.startswith(("import ", "class ")):
        exec(source, nb)


def test_one_probability_per_digit():
    output = nb["My_Model"]()(nb["np"].zeros((2, 28, 28, 1), dtype="float32")).numpy()
    assert output.shape == (2, 10)
    assert nb["np"].allclose(output.sum(axis=1), 1)
