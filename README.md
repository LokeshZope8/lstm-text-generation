# LSTM Text Generation Task

## Overview

This project trains a character-level LSTM model on Shakespeare's text and generates new text from seed inputs.

The implementation covers all requested parts:

- Dataset download and loading
- Lowercasing and punctuation removal
- Character tokenization
- Input-output sequence creation
- Training and validation split
- Embedding layer
- LSTM layer
- Dense softmax output layer
- Sparse categorical cross-entropy loss
- Adam optimizer
- Early stopping and model checkpointing
- Text generation from multiple seed inputs
- Saved model, vocabulary, training history, and generated samples

## Dataset

The script downloads the public Shakespeare text dataset from:

https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt

The original text is from the works of William Shakespeare.

## Installation

Create and activate a virtual environment, then run:

```bash
pip install -r requirements.txt
```

## Quick Test

This verifies that the code works without waiting for a long training run:

```bash
python lstm_text_generation.py --epochs 2 --max_chars 250000
```

## Recommended Training

```bash
python lstm_text_generation.py --epochs 15 --max_chars 1000000
```

Training time depends on the computer. A GPU is faster, but the program also runs on CPU.

## Output Files

After training, the program creates:

```text
artifacts/
├── best_lstm_text_generator.keras
├── vocabulary.json
├── training_history.json
└── generated_samples.txt
```

## Model Architecture

1. **Embedding layer** converts character IDs into dense vectors.
2. **LSTM layer** learns patterns and dependencies in the text.
3. **Dense softmax layer** predicts the probability of every possible next character.

## Text Generation Logic

The program begins with a seed such as:

```text
to be or not to be
```

It predicts one character, adds it to the sequence, and repeats the process until the requested output length is reached.

The `temperature` parameter controls creativity:

- `0.4` gives safer and more repetitive text.
- `0.7` gives a balanced result.
- `1.0` or higher gives more creative but less stable text.

Example:

```bash
python lstm_text_generation.py --epochs 15 --temperature 0.7
```

## Bonus Experiment Suggestions

Run two or more experiments and compare validation loss and generated-text quality.

### Experiment 1: Smaller model

```bash
python lstm_text_generation.py --epochs 10 --lstm_units 128 --sequence_length 60
```

### Experiment 2: Larger model

```bash
python lstm_text_generation.py --epochs 15 --lstm_units 512 --sequence_length 120
```

Expected observation:

- A larger sequence length can help the model learn more context.
- More LSTM units can improve capacity but increase training time and overfitting risk.
- A smaller model trains faster but may generate less coherent text.

## Suggested Submission Explanation

This project uses a character-level LSTM because it avoids out-of-vocabulary word problems and keeps the vocabulary small. The text is cleaned, converted into character IDs, and divided into fixed-length sequences. The model learns to predict the next character at every position. Early stopping and checkpointing are used to reduce overfitting and preserve the best model. During generation, the model repeatedly predicts the next character from a seed input.
