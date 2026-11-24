"""Face Engine desktop app.   python app.py [--source 0] [--set key=value]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from faceengine.gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
