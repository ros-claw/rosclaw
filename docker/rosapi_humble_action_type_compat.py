"""Apply the Humble action graph compatibility fix during image build."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from pathlib import Path

PROXY = Path("/opt/ros/humble/local/lib/python3.10/dist-packages/rosapi/proxy.py")
ORIGINAL_SHA256 = "7042b78b804ec0b69a597dda48007d679448ce3b85c89d87c4a6c7b4bca208e7"
OLD_IMPORT = b"from ros2action.api import get_action_names_and_types\n"
NEW_IMPORT = b"from rclpy.action import get_action_names_and_types\n"


def compatible_proxy(source: bytes) -> bytes | None:
    """Prepare the one-line replacement only for the verified upstream source."""
    if hashlib.sha256(source).hexdigest() != ORIGINAL_SHA256:
        return None
    return source.replace(OLD_IMPORT, NEW_IMPORT, 1)


def main() -> None:
    if not PROXY.is_file() or PROXY.is_symlink():
        print("rosapi compatibility left the changed proxy layout untouched")
        return
    original = PROXY.read_bytes()
    updated = compatible_proxy(original)
    if updated is None:
        print("rosapi compatibility left different proxy bytes untouched")
        return

    # Verify the standalone API is present in the packages installed in this image.
    from rclpy.action import get_action_names_and_types

    if not callable(get_action_names_and_types) or original == updated:
        raise RuntimeError("rosapi compatibility requires the Humble standalone action API")

    owner = PROXY.stat()
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=PROXY.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(updated)
            output.flush()
            os.fchown(output.fileno(), owner.st_uid, owner.st_gid)
            os.fchmod(output.fileno(), stat.S_IMODE(owner.st_mode))
        os.replace(temporary, PROXY)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("rosapi compatibility uses the Humble standalone action API")


if __name__ == "__main__":
    main()
