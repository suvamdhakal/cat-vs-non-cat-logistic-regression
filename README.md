# Cat vs Non-Cat Classification

A simple cat vs non-cat image classifier built using Logistic Regression from scratch with Python and NumPy. 

## What the model does: 
- Loads and preprocesses the image dataset.
- Implements sigmoid activation and forward propagation.
- Calculates cost using binary cross-entropy.
- Implements backpropagation and gradient descent.
- Trains and evaluates the model.
- Plots the cost over iterations.
- Allows predictions on custom images.

## Libraries used:
- NumPy
- Matplotlib
- h5py
- Pillow
- SciPy

## Limitations:
- A relatively small dataset causes the model to be prone to overfitting(in most cases). 
- Only accepts RGB images resized to 64×64 pixels.
- Using logistic regression makes it difficult for the model to work with complex image features.
