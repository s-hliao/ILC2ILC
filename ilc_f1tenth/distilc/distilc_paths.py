"""distilc_paths.py: lets every script import the modules of distilc's folders by their plain names (import car_model, import bank ...).
A script in a folder starts with
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # distilc/
    import distilc_paths
Code outside distilc/ (net_runner.py, the paper's scripts) puts distilc/ on sys.path and imports this first, too.
ROOT is distilc/: runs/, logs/, trajectories/ and the plan folders are there, and scripts are run from there."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
for _d in ('figures', 'hardware', 'scoring', 'training', 'planning', 'sim'):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
