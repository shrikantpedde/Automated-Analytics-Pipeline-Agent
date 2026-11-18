#!/usr/bin/env python
"""Debug script to trace the full pipeline flow."""
import tempfile
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path.cwd()))

from main import make_synthetic_olist, _run_olist_legacy
import logging

logging.basicConfig(level=logging.DEBUG)

with tempfile.TemporaryDirectory(prefix='full_test_') as tmp:
    tmp_path = Path(tmp)
    print('Creating synthetic data...')
    make_synthetic_olist(tmp_path / 'in')
    out = tmp_path / 'out'

    print(f'Running pipeline in {out}...')
    try:
        result = _run_olist_legacy(tmp_path / 'in', out, do_package=False)
        print('Result status:', result.get('status'))
        print('Result output_dir:', result.get('output_dir'))
    except Exception as e:
        print('Pipeline error:', e)
        traceback.print_exc()
        # Check what files were created
        if out.exists():
            print('Files created:', sorted([f.name for f in out.iterdir() if f.is_file()]))