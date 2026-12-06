"""
Generates the 7-day LLM Fine-Tuning roadmap notebooks for e:\llm_journey.
Optimized for 8 GB RAM + NVIDIA RTX 3050 (4 GB VRAM).
"""

import json
from pathlib import Path

def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.11"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip().splitlines(keepends=True)
    }

def code_cell(code):
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": code.strip().splitlines(keepends=True)
    }

output_dir = Path("e:/llm_journey/notebooks")
output_dir.mkdir(parents=True, exist_ok=True)
print("Notebook generator initialized.")
