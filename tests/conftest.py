import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND = os.path.join(ROOT, 'backend')
for p in (BACKEND, os.path.join(BACKEND, 'src')):
    if p not in sys.path:
        sys.path.insert(0, p)
