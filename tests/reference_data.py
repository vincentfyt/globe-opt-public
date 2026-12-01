"""Skip marker for tests that need the generated jurisdiction reference data.

The dataset globe_opt/data/jurisdiction_defaults.json is compiled from the PwC
Pillar Two Country Tracker and is not distributed with the repository. Each
user generates it with ``python scripts/build_jurisdiction_defaults.py
--publish``; until then the tests that read it, or that rely on the page
filling values from it, are skipped.
"""

from __future__ import annotations

from pathlib import Path

import pytest

BUNDLED_DEFAULTS = Path(__file__).resolve().parents[1] / "globe_opt" / "data" / "jurisdiction_defaults.json"
HAVE_REFERENCE_DATA = BUNDLED_DEFAULTS.exists()

requires_reference_data = pytest.mark.skipif(
    not HAVE_REFERENCE_DATA,
    reason="jurisdiction reference data not generated (run scripts/build_jurisdiction_defaults.py --publish)",
)
