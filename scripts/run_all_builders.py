r"""
Master builder script to regenerate all 7 notebooks in e:\llm_journey\notebooks.
"""

import subprocess
import sys
from pathlib import Path

scripts = [
    "build_day1.py",
    "build_day2.py",
    "build_day3.py",
    "build_day4.py",
    "build_day5.py",
    "build_day6.py",
    "build_day7.py",
]

scripts_dir = Path(__file__).parent

def main():
    print("Building all 7 roadmap notebooks...")
    for script in scripts:
        script_path = scripts_dir / script
        print(f"Running {script}...")
        res = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True)
        if res.returncode == 0:
            print(f"  [OK] {res.stdout.strip()}")
        else:
            print(f"  [ERROR] {res.stderr.strip()}")
            sys.exit(1)
    print("\nAll 7 notebooks built successfully in e:\\llm_journey\\notebooks!")

if __name__ == "__main__":
    main()
