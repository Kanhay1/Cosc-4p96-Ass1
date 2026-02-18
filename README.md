# COSC 4P96 — Assignment 1 

## Dataset
Fashion-MNIST (10 classes, grayscale 28×28 images)

### Dataset Location
ASS1/data/fashion-mnist/
- fashion-mnist_train.csv
- fashion-mnist_test.csv

## Setup
- Open the assignment root directory (`ASS1/`) and make sure the dataset files are located in its.
- Install required libraries
  - pip install -r requirements.txt

## Stage 1 Overview
Stage 1 prepares the dataset pipeline for the rest of the assignment:
- Load Fashion-MNIST from CSV
- Splits into train-80% val-10% test-10%
- Split for labeled-20% and unlabeled-80%
- Two preprocessing methods (min-max + z-score)
- Two data augmentations (translation/shift + noise injection)
- Save split indices and generate basic dataset statistics/plots
- To run write this in terminal
  - python3 1/run.py
- This will:
  - load Fashion-MNIST CSV
  - create fixed splits (train/val/test + labeled/unlabeled)
  - save split indices (so later stages use the exact same partitions)
  - generate Stage 1 stats/plots in results/1/


## Stage 2 Overview
Stage 2 implements the supervised baseline neural network training:
- Build a feedforward MLP classifier for Fashion-MNIST with 2 hidden layers and ReLU activations (logits output; softmax handled by cross-entropy)
- Train using only 10% labeled data
- Implement mini-batch SGD with momentum and backpropagation using cross-entropy loss
- Implement and compare three weight initializations: uniform, normal, and He(for ReLU)
- Detect overfitting using early stopping based on validation loss (moving window rule)
- Run experiments with 3 random seeds {1, 123, 12345}
- Sweep hyperparameters across learning rates {0.001, 0.01, 0.1} and momentums {0.5, 0.9, 0.99}
- To run write this in terminal
  - python3 2/run.py
- Save best results and graphs:
  - results/2/...

## Stage 3 Overview
Stage 3 improves the baseline using TWO regularization/architecture techniques:
- Option A: Weight Decay (L2 regularization)**
  - Add L2 penalty to the loss: L = LCE + (λ/2) * sum(w^2) (bias terms excluded)
  - Sweep λ ∈ {1e-5, 1e-4, 1e-3, 1e-2} (plus baseline λ=0)
  - Track the effect on weight magnitudes (L2 norm) and generalization
- Option B: Dropout**
  - Add dropout after hidden activations during training
  - Sweep dropout rates p ∈ {0.1, 0.25, 0.5} (plus baseline p=0)
  - PyTorch dropout is disabled automatically during evaluation (model.eval())
- Run experiments with 3 random seeds {1, 123, 12345}
- To run write this in terminal
  - python3 3/run.py
- Save results and graphs:
  - results/3/...

## Stage 4 Overview
Stage 4 implements semi-supervised learning to improve performance using unlabeled data from the train pool:
- Semi-supervised method: Consistency Regularization
  - Train on 10% labeled data (supervised cross-entropy loss)
  - Use the remaining unlabeled data to enforce prediction consistency under augmentation
	- Total loss: L = LCE(labeled) + λ(t) * || p(y|x_u) - p(y|x’_u) ||^2 where x’_u is an augmented version of the unlabeled image
- Augmentations used (from Stage 1)
	-	Random translation/shift
	-	Random Gaussian noise injection
	-	Values clipped back to [0, 1]
- λ(t) warm-up schedule
	-	Start λ at 0 and increase linearly up to λ_max
	-	Warm-up over first W epochs (e.g., W=10)
-	Training details
	-	Same MLP architecture as earlier stages (2 hidden layers + ReLU)
	-	Mini-batch SGD with momentum
	-	Early stopping based on validation loss (same moving window rule)
	-	Run experiments with 3 random seeds {1, 123, 12345}
-	Stage 4 now runs TWO variants
	-	Variant 1: SSL_ONLY
	  -	Uses consistency regularization only
	  -	dropout_p = 0.0
	  -	weight_decay_lambda = 0.0
	-	Variant 2: FULL (Full Pipeline)
	  -	Uses Stage 3 regularization + Stage 4 SSL together
	  -	dropout_p = 0.25
	  -	weight_decay_lambda = 1e-4
	  -	This represents the “full pipeline”
-	To run write this in terminal
	-	python3 4/run.py
- Save results and graphs:
  - results/4/...

## Stage 5 Overview
- Stage 5 maainly prints the sigma and mu values for all runs

## Training time are saved in teh terminal after each run