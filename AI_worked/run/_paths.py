"""Imported first by every run script: makes AI_worked/code importable (and, through code/core, the authors' packages)."""
import sys
from pathlib import Path

CODE = str(Path(__file__).resolve().parents[1] / "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)
