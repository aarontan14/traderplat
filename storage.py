"""Where the app keeps its files: beside the code, or in DATA_DIR. A host replaces the code's folder on every deploy, so
there DATA_DIR should be a permanent disk."""
import os
from pathlib import Path

FOLDER = Path(os.environ.get("DATA_DIR") or Path(__file__).parent)
