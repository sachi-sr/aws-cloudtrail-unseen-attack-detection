
"""
Command-line entry point for the CloudTrail ML experiment.
"""

import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment import run_experiment


def main():
    print("=" * 65)
    print("AWS CLOUDTRAIL UNSEEN ATTACK DETECTION")
    print("Six-model research experiment")
    print("=" * 65)

    run_experiment()


if __name__ == "__main__":
    main()

