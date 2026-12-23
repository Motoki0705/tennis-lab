from __future__ import annotations

import os
import subprocess
import sys


def test_seed_derivation_is_independent_of_python_hash_seed() -> None:
    script = (
        "from src.tasks.base.data.rng import derive_seed; "
        "print(derive_seed(42, 'dataset', 'train'))"
    )
    outputs = []
    for hash_seed in ("1", "987654"):
        environment = dict(os.environ)
        environment["PYTHONHASHSEED"] = hash_seed
        outputs.append(
            subprocess.check_output(
                [sys.executable, "-c", script],
                text=True,
                env=environment,
                timeout=120,
            ).strip()
        )
    assert outputs[0] == outputs[1]
