"""Command-line entry point for the ADKN pipeline.

Configuration lives in ``run/config.py``. Edit the ``Config`` class there to
point at your data and output directory, then run::

    python main.py

You can also override individual fields before launching::

    from run.config import Config
    from run.pipeline import run
    Config.EPOCHS = 500
    Config.HYPEROPT_ENABLED = False
    run(Config)
"""

import os
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import warnings
warnings.filterwarnings('ignore')

# Make the project root importable so `Data`, `model`, `run`, `utils` resolve.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run.config import Config
from run.pipeline import run


def main():
    run(Config)


if __name__ == "__main__":
    main()
