"""Execute the actual deliverable cells in order, with local publication off.

Only the network publication setting is overridden. The delivered notebook
keeps its required-GitHub default and the complete LIGHT research budget.
"""
from pathlib import Path
import contextlib
import hashlib
import json
import os
import sys
import time
import traceback
import nbformat
from IPython.core.interactiveshell import InteractiveShell

root = Path(__file__).resolve().parent
notebook_path = root/'deliverable'/'Active_Hypothesis_GA_DKL_v3.ipynb'
working = root/'validation_runs'
working.mkdir(exist_ok=True)
notebook = nbformat.read(notebook_path, as_version=4)
os.chdir(working)
shell = InteractiveShell.instance()
rows = []
started = time.perf_counter()
success = False
try:
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != 'code':
            continue
        code = cell.source
        code = code.replace('GITHUB_MODE = "required"', 'GITHUB_MODE = "off"')
        beginning = time.perf_counter()
        print(f'CELL {index} START', flush=True)
        result = shell.run_cell(code, store_history=False)
        error = result.error_before_exec or result.error_in_exec
        rows.append(dict(cell=index, status='failed' if error else 'completed',
                         wall_s=time.perf_counter()-beginning,
                         error=None if error is None else repr(error)))
        print(f'CELL {index} {rows[-1]["status"]} {rows[-1]["wall_s"]:.2f}s', flush=True)
        if error is not None:
            raise RuntimeError(f'Notebook cell {index} failed: {error}') from error
    success = True
finally:
    result = shell.user_ns.get('RESULT', {})
    config = shell.user_ns.get('CONFIG', {})
    run_dir = shell.user_ns.get('RUN_DIR')
    record = dict(status='completed' if success else 'failed',
                  notebook=notebook_path.name,
                  notebook_sha256=hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
                  network_override='GITHUB_MODE=off for local validation; published default remains required',
                  profile=config.get('profile'),
                  run_dir=str(run_dir) if run_dir is not None else None,
                  wall_s=time.perf_counter()-started,
                  cells=rows, manifest=result.get('manifest'),
                  validation=shell.user_ns.get('VALIDATION'))
    (working/'notebook_execution_receipt.json').write_text(json.dumps(record, indent=2, default=str)+'\n')
    print('EXECUTION RECEIPT:', working/'notebook_execution_receipt.json', flush=True)
if not success:
    sys.exit(1)
