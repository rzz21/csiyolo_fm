import json
from pathlib import Path
import torch
from multipath.paths import relocate

def is_equivalent_inference(args):
    if args.checkpoint:
        state=relocate(torch.load(args.checkpoint,map_location='cpu',weights_only=False))
        return state['args'].get('cluster_target')=='moment-equivalent'
    if args.pipeline_dir:
        flow=json.loads((Path(args.pipeline_dir)/'workflow.json').read_text())
        return flow['args'].get('cluster_target')=='moment-equivalent'
    return False
