import numpy as np


def make_impulse_train(
    length: int, positions: list[int], rng: np.random.Generator
) -> np.ndarray:
    signal: np.ndarray = rng.normal(0.0, 0.01, size=length).astype(np.float32)
    for position in positions:
        signal[position : position + 20] += 1.0
    return signal
