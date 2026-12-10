"""Checks that RocketSim can find and load your collision meshes.

Run it from C:\\Users\\Raul\\rl-bot with the venv active:
    python check_meshes.py
"""
import os
from pathlib import Path

here = Path(__file__).resolve().parent
meshes = here / "collision_meshes"

# 1. Is the folder there, with the right name?
if not meshes.is_dir():
    if (here / "collision-meshes").is_dir():
        raise SystemExit("Found 'collision-meshes' (hyphen). Rename it to "
                         "'collision_meshes' (underscore) and run this again.")
    raise SystemExit(f"No collision_meshes folder in {here}. "
                     "Copy the dumper's output folder here first.")

# 2. Are there mesh files, and in the layout RocketSim expects?
cmf_files = list(meshes.rglob("*.cmf"))
print(f"Found {len(cmf_files)} .cmf files.")
for sub in sorted(p for p in meshes.iterdir() if p.is_dir()):
    print(f"  {sub.name}/: {len(list(sub.glob('*.cmf')))} files")
if not cmf_files:
    raise SystemExit("The folder has no .cmf files, so the dump didn't work.")
if not list((meshes / "soccar").glob("*.cmf")):
    print("WARNING: RocketSim loads the standard arena from collision_meshes/soccar/. "
          "If your .cmf files sit loose in collision_meshes/, make a 'soccar' "
          "subfolder and move them into it.")

# 3. Can RLGym's simulator actually start with them?
os.chdir(here)  # RocketSim looks for collision_meshes in the current folder
from rlgym.rocket_league.sim import RocketSimEngine

engine = RocketSimEngine()
print("RocketSimEngine started. Read the lines above for any RocketSim "
      "warnings; a 'hash mismatch' warning is harmless.")
