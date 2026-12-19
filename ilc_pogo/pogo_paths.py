"""pogo_paths.py: lets every script import the modules of ilc_pogo's folders by their plain names (import common, import ci ...).
A script in a folder starts with
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))     # ilc_pogo/
    import pogo_paths
CODE is ilc_pogo/. ROOT holds runs/ and logs/: $POGO_ROOT if set; else the folder of the script that was started, if it has its own runs/
(log/pogo_servo holds links to these scripts and a second set of runs); else ilc_pogo/."""
import os
import sys

CODE = os.path.dirname(os.path.realpath(__file__))
_started = os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv and sys.argv[0] else CODE      # a link is not followed here
ROOT = os.path.abspath(os.environ.get('POGO_ROOT') or (_started if os.path.isdir(os.path.join(_started, 'runs')) else CODE))
for _d in ('experiments', 'figures', 'scoring', 'baselines', 'training', 'sim'):
    _p = os.path.join(CODE, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
