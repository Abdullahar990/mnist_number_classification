# MNIST digit classification

A small convolutional network, written as a Keras subclass model, that classifies handwritten digits.

**More:** https://m-abdullah-ab.vercel.app/notebooks

![Saved output of the notebook](output.png)

Saved test accuracy after 5 epochs: **0.9724** (loss 0.1417). These numbers and the picture come from the run saved in the notebook, which was not repeated when the dependencies were pinned.

## Run it

```sh
pip install -r requirements.txt jupyter
jupyter notebook mnist_number_classification_dataset.ipynb
```

## Tests

```sh
pip install pytest
pytest
```

Tested: the model gives one probability per digit. CI also trains and evaluates by running the whole notebook.

## Limits

- A learning exercise on a standard dataset.
