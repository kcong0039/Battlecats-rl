"""Play the real Battle Cats with the agent trained in BCU. See realgame/README.md."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AGENT = os.path.join(ROOT, "agent")
if AGENT not in sys.path:
    sys.path.insert(0, AGENT)          # bcenv, model, lineups live in agent/
