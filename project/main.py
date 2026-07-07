from __future__ import annotations

# Canonical runtime entrypoint lives under webcam_sensing.runtime_entry.
from webcam_sensing.runtime_entry import main


if __name__ == "__main__":
    raise SystemExit(main())
