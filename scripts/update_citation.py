#!/usr/bin/env python3
"""
Update CITATION.cff with the current version from kinisi/__init__.py.

This script reads the version from kinisi/__init__.py and updates the
version and date-released fields in CITATION.cff accordingly.

Usage:
    python scripts/update_citation.py
"""

import re
import sys
from datetime import date
from pathlib import Path


def get_version() -> str:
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
    version = get_version()
    update_citation_cff(version)


if __name__ == '__main__':
    sys.exit(main())
