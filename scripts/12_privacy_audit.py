"""12: Privacy audit of outputs/public/ (spec §9).

Fails (non-zero exit) if any public file looks like it leaks restricted data:
identifier columns or cells below the minimum size. Prints only file names and
violation reasons — never file contents.
"""
from __future__ import annotations

import sys

import _common as C

from lak_response_profiles.privacy import audit_public_dir

PUBLIC_DIR = C.REPO_ROOT / "outputs" / "public"


def main() -> int:
    violations = audit_public_dir(PUBLIC_DIR)
    if violations:
        print(f"PRIVACY AUDIT FAILED: {len(violations)} violation(s)")
        for v in violations:
            print(f"  - {v}")
        return 1
    print("Privacy audit passed: no disclosure violations in outputs/public/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
