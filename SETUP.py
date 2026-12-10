#!/usr/bin/env python3

"""
Create a Python 3.12 virtual environment for MRI reconstruction.

Usage:
    python3 SETUP.py recon
    python3 SETUP.py recon --force
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


# =============================================================================
# Configuration
# =============================================================================

PYTHON = "python3.12"

NUMPY = "1.26.4"
SCIPY = "1.15.3"

PACKAGES = [
    "MIRTorch[cufinufft]",
    "nibabel",
    "matplotlib",
]

# CUDA 12.6 supports NVIDIA drivers >= 525.60.13
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
CUDA_MIN_DRIVER = (525, 60, 13)


# =============================================================================
# Utilities
# =============================================================================

def run(command, *, check=True):
    """Run a subprocess and display its output."""
    print(f"\n> {' '.join(map(str, command))}")
    return subprocess.run(command, check=check)


def detect_gpu():
    """Detect NVIDIA GPU and driver using nvidia-smi."""

    if not shutil.which("nvidia-smi"):
        return None, None

    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        return None, None

    line = result.stdout.strip().splitlines()[0]
    name, driver = map(str.strip, line.split(",", 1))

    return name, driver


def driver_version(version):
    """Convert a driver version string into a comparable tuple."""
    return tuple(map(int, re.findall(r"\d+", version)[:3]))


def select_torch_index(driver):
    """Select a compatible PyTorch CUDA wheel index."""

    if driver is None:
        return None

    if driver_version(driver) >= CUDA_MIN_DRIVER:
        return CUDA_INDEX

    return None


# =============================================================================
# Environment setup
# =============================================================================

def main():

    parser = argparse.ArgumentParser(
        description="Create an MRI reconstruction environment."
    )

    parser.add_argument(
        "name",
        type=Path,
        help="Name or path of the virtual environment.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete an existing environment before creating it.",
    )

    args = parser.parse_args()

    env = args.name.expanduser().resolve()

    # -------------------------------------------------------------------------
    # Locate Python 3.12
    # -------------------------------------------------------------------------

    python = shutil.which(PYTHON)

    if python is None:
        parser.error(f"{PYTHON} was not found on PATH.")

    print(f"\nPython: {python}")

    # -------------------------------------------------------------------------
    # Detect GPU
    # -------------------------------------------------------------------------

    gpu, driver = detect_gpu()

    if gpu:
        print(f"GPU:    {gpu}")
        print(f"Driver: {driver}")
    else:
        print("NVIDIA GPU: Not detected.")

    cuda_index = select_torch_index(driver)

    if cuda_index:
        print("PyTorch: CUDA 12.6")
    else:
        print("PyTorch: CPU")

    # -------------------------------------------------------------------------
    # Create virtual environment
    # -------------------------------------------------------------------------

    if env.exists():

        if not args.force:
            parser.error(
                f"Environment already exists: {env}\n"
                "Use --force to recreate it."
            )

        shutil.rmtree(env)

    print(f"\nCreating environment: {env}")

    run([python, "-m", "venv", str(env)])

    # Determine environment executables
    if sys.platform == "win32":
        bin_dir = env / "Scripts"
    else:
        bin_dir = env / "bin"

    pip = bin_dir / "pip"
    python = bin_dir / "python"

    # -------------------------------------------------------------------------
    # Upgrade pip
    # -------------------------------------------------------------------------

    run([str(python), "-m", "pip", "install", "--upgrade", "pip"])

    # -------------------------------------------------------------------------
    # Install pinned numerical dependencies
    # -------------------------------------------------------------------------

    print("\nInstalling NumPy and SciPy...")

    run([
        str(pip),
        "install",
        f"numpy=={NUMPY}",
        f"scipy=={SCIPY}",
    ])

    # -------------------------------------------------------------------------
    # Install PyTorch
    # -------------------------------------------------------------------------

    print("\nInstalling PyTorch...")

    command = [
        str(pip),
        "install",
        "torch",
    ]

    if cuda_index:
        command += ["--index-url", cuda_index]

    run(command)

    # -------------------------------------------------------------------------
    # Install remaining packages with version constraints
    # -------------------------------------------------------------------------

    print("\nInstalling MRI packages...")

    with NamedTemporaryFile(mode="w", suffix=".txt") as constraints:

        constraints.write(
            f"numpy=={NUMPY}\n"
            f"scipy=={SCIPY}\n"
        )

        constraints.flush()

        run([
            str(pip),
            "install",
            "-c", constraints.name,
            *PACKAGES,
        ])

    # -------------------------------------------------------------------------
    # Verify installation
    # -------------------------------------------------------------------------

    print("\nVerifying installation...")

    verification = r"""
import torch
import numpy
import scipy
import nibabel
import matplotlib
import mirtorch

print(f"PyTorch:     {torch.__version__}")
print(f"CUDA:        {torch.version.cuda}")
print(f"CUDA usable: {torch.cuda.is_available()}")
print(f"NumPy:       {numpy.__version__}")
print(f"SciPy:       {scipy.__version__}")
print(f"MIRTorch:    {mirtorch.__file__}")

if torch.cuda.is_available():
    print(f"GPU:         {torch.cuda.get_device_name(0)}")
"""

    run([str(python), "-c", verification])

    run([str(pip), "check"])

    print("\n" + "=" * 65)
    print("Environment successfully created!")
    print("=" * 65)

    print(f"\nLocation: {env}")

    print("\nActivate with:")
    print(f"    source {env}/bin/activate")


if __name__ == "__main__":
    main()
