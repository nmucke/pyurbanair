"""Put papers/SCALES_experiments on sys.path so tests import its scripts."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
