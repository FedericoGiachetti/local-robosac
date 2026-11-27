"""Local ROBOSAC: region-wise leave-one-out consensus for collaborative 3D detection under spatially targeted attacks.

The detector, the fusion and the post-processing are the unchanged code of ROBOSAC (Li et al., ICCV 2023) in
``coperception/``. This package adds the localized attack, the Global and Local consensus rules, the oracles and the
evaluation protocol. Importing it makes the authors' ``coperception`` package importable.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DETECTOR_ROOT = ROOT / "coperception"  # directory that contains the authors' ``coperception`` package

if str(DETECTOR_ROOT) not in sys.path:
    sys.path.insert(0, str(DETECTOR_ROOT))

# Agents of the V2X-Sim scenes used here: agent 1 is the ego, agent 0 is the roadside unit.
EGO = 1
PEERS = (0, 2, 3, 4, 5)
