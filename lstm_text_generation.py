"""
LSTM Text Generation using TensorFlow/Keras.

This project:
1. Downloads a public-domain Shakespeare text dataset.
2. Cleans and tokenizes it at character level.
3. Creates input-output sequence pairs.
4. Builds and trains an Embedding + LSTM + Dense model.
5. Generates text from different seed inputs.

Run:
    python lstm_text_generation.py --epochs 15

For a quick test:
    python lstm_text_generation.py --epochs 2 --max_chars 250000
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf


DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"
DEFAULT_DATA_PATH = Path("data/shakespeare.txt")
ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "best_lstm_text_generator.keras"
VOCAB_PATH = ARTIFACT_DIR / "vocabulary.json"
HISTORY_PATH = ARTIFACT_DIR / "training_history.json"
OUTPUT_PATH = ARTIFACT_DIR / "generated_samples.txt"


def set_reproducibility(seed: int = 42) -> None:
    """Set random seeds to make experiments more reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def download_dataset(url: str, destination: Path) -> Path:
    """Download the dataset only when it does not already exist."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists():
        print(f"Using existing dataset: {destination}")
        return destination

    print("Downloading Shakespeare dataset...")
    try:
        urllib.request.urlretrieve(url, destination)
    except Exception as exc:
        raise RuntimeError(
            "Dataset download failed. Check your internet connection or place "
            f"a text file manually at {destination}."
        ) from exc

    print(f"Dataset saved to: {destination}")
    return destination


def clean_text(text: str) -> str:
    """
    Convert text to lowercase and remove punctuation.

    New lines are converted to spaces, repeated spaces are reduced,
    and only lowercase letters plus spaces are retained.
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_vocabulary(text: str) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Create character-to-index and index-to-character mappings."""
    vocabulary = sorted(set(text))

    if not vocabulary:
        raise ValueError("The cleaned dataset is empty.")

    char_to_index = {char: index for index, char in enumerate(vocabulary)}
    index_to_char = {index: char for char, index in char_to_index.items()}
    return vocabulary, char_to_index, index_to_char


def encode_text(text: str, char_to_index: Dict[str, int]) -> np.ndarray:
    """Convert characters to integer token IDs."""
    return np.array([char_to_index[char] for char in text], dtype=np.int32)


def create_datasets(
    encoded_text: np.ndarray,
    sequence_length: int,
    batch_size: int,
    validation_fraction: float,
    seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, int, int]:
    """
    Create training and validation datasets.

    Each training example contains:
        input:  sequence_length character IDs
        target: the next sequence_length character IDs shifted by one position
    """
    if len(encoded_text) <= sequence_length + 1:
        raise ValueError("The dataset is too small for the chosen sequence length.")

    split_index = int(len(encoded_text) * (1 - validation_fraction))
    train_tokens = encoded_text[:split_index]
    validation_tokens = encoded_text[split_index - sequence_length :]

    def make_dataset(tokens: np.ndarray, shuffle: bool) -> tf.data.Dataset:
        token_dataset = tf.data.Dataset.from_tensor_slices(tokens)

        sequences = token_dataset.batch(
            sequence_length + 1,
            drop_remainder=True,
        )

        def split_input_target(sequence: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
            return sequence[:-1], sequence[1:]

        dataset = sequences.map(
            split_input_target,
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        if shuffle:
            dataset = dataset.shuffle(
                buffer_size=10000,
                seed=seed,
                reshuffle_each_iteration=True,
            )

        return dataset.batch(batch_size, drop_remainder=True).prefetch(
            tf.data.AUTOTUNE
        )

    train_dataset = make_dataset(train_tokens, shuffle=True)
    validation_dataset = make_dataset(validation_tokens, shuffle=False)

    train_sequences = max(1, len(train_tokens) // (sequence_length + 1))
    validation_sequences = max(
        1, len(validation_tokens) // (sequence_length + 1)
    )

    return (
        train_dataset,
        validation_dataset,
        train_sequences,
        validation_sequences,
    )


def build_model(
    vocabulary_size: int,
    embedding_dim: int,
    lstm_units: int,
    dropout_rate: float,
) -> tf.keras.Model:
    """Build an Embedding + LSTM + Dense text-generation model."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(None,), dtype=tf.int32),
            tf.keras.layers.Embedding(
                input_dim=vocabulary_size,
                output_dim=embedding_dim,
                name="embedding",
            ),
            tf.keras.layers.LSTM(
                lstm_units,
                return_sequences=True,
                dropout=dropout_rate,
                name="lstm",
            ),
            tf.keras.layers.Dense(
                vocabulary_size,
                activation="softmax",
                name="token_prediction",
            ),
        ],
        name="lstm_text_generator",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    return model


def train_model(
    model: tf.keras.Model,
    train_dataset: tf.data.Dataset,
    validation_dataset: tf.data.Dataset,
    epochs: int,
) -> tf.keras.callbacks.History:
    """Train with early stopping, checkpointing, and learning-rate reduction."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    return model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
    )


def sample_next_token(
    probabilities: np.ndarray,
    temperature: float,
) -> int:
    """
    Select the next token using temperature-based sampling.

    Lower temperature: safer and more repetitive.
    Higher temperature: more creative but less predictable.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = np.clip(probabilities, 1e-9, 1.0)

    logits = np.log(probabilities) / temperature
    logits -= np.max(logits)
    adjusted = np.exp(logits)
    adjusted /= adjusted.sum()

    return int(np.random.choice(len(adjusted), p=adjusted))


def normalize_seed(seed_text: str, allowed_chars: set[str]) -> str:
    """Clean the seed and remove characters that are absent from the vocabulary."""
    seed_text = clean_text(seed_text)
    seed_text = "".join(char for char in seed_text if char in allowed_chars)

    if not seed_text:
        raise ValueError(
            "The seed text became empty after cleaning. Use normal English letters."
        )

    return seed_text


def generate_text(
    model: tf.keras.Model,
    seed_text: str,
    char_to_index: Dict[str, int],
    index_to_char: Dict[int, str],
    sequence_length: int,
    generation_length: int,
    temperature: float,
) -> str:
    """Generate new text one character at a time."""
    allowed_chars = set(char_to_index)
    cleaned_seed = normalize_seed(seed_text, allowed_chars)

    generated = list(cleaned_seed)
    current_input = [
        char_to_index[char] for char in cleaned_seed[-sequence_length:]
    ]

    for _ in range(generation_length):
        padded_input = tf.keras.preprocessing.sequence.pad_sequences(
            [current_input],
            maxlen=sequence_length,
            padding="pre",
            truncating="pre",
            value=char_to_index.get(" ", 0),
        )

        predictions = model.predict(padded_input, verbose=0)
        next_probabilities = predictions[0, -1]
        next_index = sample_next_token(next_probabilities, temperature)

        next_char = index_to_char[next_index]
        generated.append(next_char)

        current_input.append(next_index)
        current_input = current_input[-sequence_length:]

    return "".join(generated)


def save_vocabulary(vocabulary: List[str]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with VOCAB_PATH.open("w", encoding="utf-8") as file:
        json.dump(vocabulary, file, ensure_ascii=False, indent=2)


def save_training_history(history: tf.keras.callbacks.History) -> None:
    serializable_history = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(serializable_history, file, indent=2)


def save_generated_samples(samples: List[Tuple[str, str]]) -> None:
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for seed, output in samples:
            file.write(f"SEED: {seed}\n")
            file.write(f"GENERATED TEXT:\n{output}\n")
            file.write("\n" + "=" * 80 + "\n\n")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM text generator.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--sequence_length", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--lstm_units", type=int, default=256)
    parser.add_argument("--dropout_rate", type=float, default=0.2)
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument("--generation_length", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--max_chars",
        type=int,
        default=1000000,
        help="Maximum number of cleaned characters used for training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    set_reproducibility(args.seed)

    dataset_path = download_dataset(DATASET_URL, DEFAULT_DATA_PATH)

    raw_text = dataset_path.read_text(encoding="utf-8")
    cleaned_text = clean_text(raw_text)

    if args.max_chars > 0:
        cleaned_text = cleaned_text[: args.max_chars]

    vocabulary, char_to_index, index_to_char = build_vocabulary(cleaned_text)
    encoded_text = encode_text(cleaned_text, char_to_index)

    print(f"\nCleaned characters: {len(cleaned_text):,}")
    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Vocabulary: {vocabulary}")

    (
        train_dataset,
        validation_dataset,
        train_sequences,
        validation_sequences,
    ) = create_datasets(
        encoded_text=encoded_text,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    print(f"Approximate training sequences: {train_sequences:,}")
    print(f"Approximate validation sequences: {validation_sequences:,}")

    model = build_model(
        vocabulary_size=len(vocabulary),
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        dropout_rate=args.dropout_rate,
    )

    model.summary()
    save_vocabulary(vocabulary)

    history = train_model(
        model=model,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        epochs=args.epochs,
    )

    save_training_history(history)

    if MODEL_PATH.exists():
        model = tf.keras.models.load_model(MODEL_PATH)

    seeds = [
        "to be or not to be",
        "the king",
        "my love",
    ]

    samples: List[Tuple[str, str]] = []

    print("\nGENERATED TEXT SAMPLES")
    print("=" * 80)

    for seed_text in seeds:
        generated = generate_text(
            model=model,
            seed_text=seed_text,
            char_to_index=char_to_index,
            index_to_char=index_to_char,
            sequence_length=args.sequence_length,
            generation_length=args.generation_length,
            temperature=args.temperature,
        )
        samples.append((seed_text, generated))

        print(f"\nSeed: {seed_text}")
        print(generated)
        print("-" * 80)

    save_generated_samples(samples)

    print("\nSaved files:")
    print(f"- Best model: {MODEL_PATH}")
    print(f"- Vocabulary: {VOCAB_PATH}")
    print(f"- Training history: {HISTORY_PATH}")
    print(f"- Generated samples: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
