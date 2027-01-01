#!/usr/bin/env python3
"""
Update CITATION.cff with the current version.

This script updates the version and date-released fields in CITATION.cff.
The version can be provided via the --version argument (e.g., from a release
tag), or read from kinisi/__init__.py if not provided.

Usage:
    python scripts/update_citation.py                    # read from __init__.py
    python scripts/update_citation.py --version 2.1.1   # use given version
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path


def get_version_from_init() -> str:
    """Read the version from kinisi/__init__.py."""
    init_file = Path(__file__).parent.parent / 'kinisi' / '__init__.py'
    content = init_file.read_text()
    match = re.search(r"__version__\s*=\s*['\"]([\d.]+)['\"]", content)
    if match:
        return match.group(1)
    raise ValueError(f'Could not find __version__ in {init_file}')


def update_citation_cff(version: str) -> None:
    """Update the version and date-released fields in CITATION.cff."""
    cff_file = Path(__file__).parent.parent / 'CITATION.cff'
    content = cff_file.read_text()

    # Update version
    content = re.sub(r'version:\s*"[\d.]+"', f'version: "{version}"', content)

    # Update date-released to today
    today = date.today().isoformat()
    content = re.sub(r'date-released:\s*[\d-]+', f'date-released: {today}', content)

    cff_file.write_text(content)
    print(f'Updated CITATION.cff: version={version}, date-released={today}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Update CITATION.cff version and date')
    parser.add_argument(
        '--version',
        type=str,
        default=None,
        help='Version to write (e.g., from release tag). If not provided, reads from kinisi/__init__.py.',
    )
    args = parser.parse_args()

    version = args.version if args.version else get_version_from_init()
    # Strip leading 'v' if present (e.g., 'v2.1.1' -> '2.1.1')
    version = version.lstrip('v')
    update_citation_cff(version)


if __name__ == '__main__':
    sys.exit(main())
