#!/usr/bin/env python
"""Validate local PRW files against the pinned DICL annotation JSON."""

import argparse
import json
from pathlib import Path

try:
    from .config import DEFAULT_PRW_ROOT, validate_prw
except ImportError:
    from config import DEFAULT_PRW_ROOT, validate_prw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prw-root', type=Path, default=DEFAULT_PRW_ROOT)
    parser.add_argument('--dicl-root', type=Path, default=Path(__file__).resolve().parents[2] / 'external' / 'DICL')
    args = parser.parse_args()
    try:
        counts = validate_prw(args.prw_root, args.dicl_root)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({'prw_root': str(args.prw_root.expanduser().resolve()), **counts}, indent=2))


if __name__ == '__main__':
    main()
