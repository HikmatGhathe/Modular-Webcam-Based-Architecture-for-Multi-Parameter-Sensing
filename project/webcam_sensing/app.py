from __future__ import annotations

if __package__ is None or __package__ == "":
    # Support running this file directly (e.g., VS Code "Run Python File").
    import os
    import sys

    _ROOT = os.path.dirname(os.path.dirname(__file__))
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from webcam_sensing.runtime_entry import main
else:
    from .runtime_entry import main


if __name__ == "__main__":
    raise SystemExit(main())
