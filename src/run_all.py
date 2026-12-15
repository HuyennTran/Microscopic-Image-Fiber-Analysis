# Experiment runner: original baseline + 6 DIP methods, same CNN/settings.
import subprocess
import sys
from .dip import METHODS


def main():
    for method in METHODS:
        print(f"\n{method}")
        subprocess.run([sys.executable, "-m", "src.train", "--method", method], check=True)


if __name__ == "__main__":
    main()
