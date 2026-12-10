import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import sys

import cv2
import numpy as np


def measure(_):
    print("worker: before cv2.setNumThreads", flush=True)
    cv2.setNumThreads(1)
    print("worker: after cv2.setNumThreads", flush=True)
    return cv2.getNumThreads()


if __name__ == "__main__":
    if sys.argv[2] == "warm":
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print("parent mode, threads:", sys.argv[1], cv2.getNumThreads(), flush=True)
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context(sys.argv[1])) as pool:
        print("result:", pool.submit(measure, 0).result(), flush=True)
