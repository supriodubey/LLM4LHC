"""Where the amplitude tests find their inputs on this machine (src/utils/servers.py): the MadGraph-default
dataset (data/amplitude/madgraph_default) and the pretrained models of the server, and the cfm_head commit the
amplitude branch starts from, the reference of the tests that compare the CFM path with it. The tests import ROOT,
AMPLITUDE_DIR, MODELS and CFM_HEAD_COMMIT from here; the import puts the repository root on sys.path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import servers  # noqa: E402

SERVER = servers.current()[0]
AMPLITUDE_DIR = Path(servers.Dataset("madgraph_default").amplitude_dir(SERVER))   # holds processes/<folder>/
MODELS = Path(SERVER.paths["models"])
CFM_HEAD_COMMIT = "3e19bc3b61107e80c61a1b0b0aba1b1b9257decf"
