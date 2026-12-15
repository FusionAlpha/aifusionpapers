"""Build the Linux OpenMP shared library in place."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with TemporaryDirectory(dir=root) as temp:
        library = Path(temp) / "_openmp_native.so"
        subprocess.run(
            [
                args.cxx,
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-fopenmp",
                "-march=native",
                str(root / "_openmp.cpp"),
                "-o",
                str(library),
            ],
            check=True,
        )
        library.replace(root / library.name)
    print(root / "_openmp_native.so")


if __name__ == "__main__":
    main()
