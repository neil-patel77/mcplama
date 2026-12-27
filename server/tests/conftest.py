# SPDX-License-Identifier: AGPL-3.0-or-later
import pathlib
import sys

# Make `app` importable when pytest runs from the server/ directory or from the repo root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
