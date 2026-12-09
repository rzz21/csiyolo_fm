"""Portable machine roots; repository-relative paths keep their existing layout."""
import os
from pathlib import Path


def base_dir():return Path(os.environ.get('CSIYOLO_BASE_DIR','/home/zhizhen')).expanduser()
def scenario_root():return Path(os.environ.get('CSIYOLO_SCENARIO_ROOT',str(base_dir()/'scenarios'))).expanduser()
def temp_root():return Path(os.environ.get('CSIYOLO_TEMP_ROOT','/tmp/multipath_pretrain')).expanduser()
def output_root():return Path(os.environ.get('CSIYOLO_OUTPUT_ROOT',str(Path(__file__).resolve().parent/'outputs'))).expanduser()


def relocate(value):
    """Map stored old-machine absolute paths on read; never rewrite history files."""
    if isinstance(value,dict):return {k:relocate(v) for k,v in value.items()}
    if isinstance(value,list):return [relocate(v) for v in value]
    if isinstance(value,tuple):return tuple(relocate(v) for v in value)
    if isinstance(value,Path):return Path(relocate(str(value)))
    if isinstance(value,str):
        mappings=[('/home/zhizhen/scenarios',str(scenario_root())),('/home/zhizhen',str(base_dir()))]
        if 'CSIYOLO_TEMP_ROOT' in os.environ:mappings.insert(0,('/tmp/multipath_pretrain',str(temp_root())))
        for old,new in mappings:
            if value==old or value.startswith(old+'/'):return new+value[len(old):]
    return value
