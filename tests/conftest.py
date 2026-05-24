"""
pytest configuration — adds the project src tree to sys.path so
tests can import modules without installation.
"""

import sys
import os

_src = os.path.join(os.path.dirname(__file__), '..')
if _src not in sys.path:
    sys.path.insert(0, os.path.abspath(_src))
