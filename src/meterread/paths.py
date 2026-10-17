"""Project resource location, independent of component nesting."""
import os
from pathlib import Path

# For a non-editable installation set METERREAD_ROOT to the experiment workspace.
PROJECT_ROOT = Path(os.environ.get('METERREAD_ROOT', Path(__file__).resolve().parents[2])).resolve()
