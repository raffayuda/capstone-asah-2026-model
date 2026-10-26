"""Konfigurasi pytest: pastikan root project ada di sys.path.

Dengan begitu `from src...` dan `from app...` dapat diimpor dari folder tests/
tanpa perlu pemasangan paket.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
