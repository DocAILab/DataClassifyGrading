"""Locate and load the native M9 execution modules."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
DEPS=Path(os.environ.get('FINANCE_DEPENDENCY_HOME',str(ROOT/'dependencies')))
N100=DEPS/'finance_program_student_n100_20261024_r2'
BASE=DEPS/'finance_program_termination_first_20261025_r2'

def raw(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(value):return hashlib.sha256(raw(value)).hexdigest()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def native():
    if str(N100) not in sys.path:sys.path.insert(0,str(N100))
    if str(BASE) not in sys.path:sys.path.append(str(BASE))
    if str(ROOT) in sys.path:sys.path.remove(str(ROOT))
    sys.path.insert(0,str(ROOT))
    import eval_runtime
    return eval_runtime
