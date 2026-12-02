"""Move legacy outputs to scene/array/method/timestamp; default prints the plan."""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.common import ROOT, dump_json, method_name


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default=str(ROOT/'outputs'))
    parser.add_argument('--apply', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args(); root = Path(args.output_dir).resolve()
    moves = {}; used = set(); info = {}
    for category in ['train', 'test', 'data', 'stats', 'visualize', 'compare']:
        for group in sorted((root/category).glob('[0-9]*')):
            if not group.is_dir():
                continue
            markers = {p.parent: p for name in ['run_args.json', 'prepare_args.json', 'comparison.json'] for p in group.rglob(name)}
            for old, marker in sorted(markers.items()):
                settings = json.loads(marker.read_text())
                view = settings.get('effective_data_view', settings)
                array = view.get('array', 'upa' if 'upa' in str(old.relative_to(group)) else 'ula')
                method = method_name(SimpleNamespace(**view))
                if 'before' in old.name:
                    method = 'cancel_before'
                elif 'estimated' in old.name:
                    method = 'cancel'
                elif 'oracle' in old.name:
                    method = 'oracle'
                if category == 'compare': method = 'direct_oracle'
                scene = 'deepmimov3_city18'  # This migration handles the existing City18 legacy runs.
                parent = root/category/scene
                parent = parent/'paths' if category == 'data' else parent/array/method
                stamp = (datetime.strptime(group.name[:15], '%Y%m%d_%H%M%S').replace(tzinfo=ZoneInfo('Asia/Shanghai'))
                         if old.parent == group else datetime.fromtimestamp(marker.stat().st_mtime, ZoneInfo('Asia/Shanghai')))
                new = parent/stamp.strftime('%Y%m%d_%H%M%S')
                while new in used or new.exists():
                    stamp += timedelta(seconds=1); new = parent/stamp.strftime('%Y%m%d_%H%M%S')
                used.add(new); moves[old] = new
                info[old] = {'array': array, 'method': 'paths' if category=='data' else method, 'scene_tag': scene}
    report_old = root/'test/20261027_171010_064435/RESULTS.md'
    if report_old.exists(): moves[report_old] = root/'test/RESULTS.md'
    print(json.dumps({str(k):str(v) for k,v in moves.items()}, indent=2))
    if not args.apply or not moves:
        return
    # Resolve all existing relative Markdown links before moving their source files.
    documents = {}
    def translated(path):
        for old, new in sorted(moves.items(), key=lambda kv: -len(str(kv[0]))):
            if path == old or old in path.parents:
                return new/path.relative_to(old)
        return path
    for doc in ROOT.rglob('*.md'):
        if 'migrations' in doc.parts: continue
        dest = translated(doc)
        def link(match):
            label, target = match.groups()
            if '://' in target or target.startswith('#'): return match[0]
            absolute = (doc.parent/target).resolve()
            moved = translated(absolute)
            if moved != absolute or dest != doc:
                return f'[{label}]({os.path.relpath(moved, dest.parent)})'
            return match[0]
        documents[dest] = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, doc.read_text())
    aliases = {p:p.resolve() for p in (root/'data').iterdir() if p.is_symlink()}
    # Move workflow-owned console logs into the corresponding experiment.
    for old in info:
        for ancestor in old.parents:
            if ancestor == root: break
            candidate = ancestor/'logs'/f'{info[old]["array"]}_{old.name}.log'
            if candidate.exists():
                shutil.move(candidate, old/'run.log'); break
    for old,new in moves.items():
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old, new)
    for alias, target in aliases.items():
        alias.unlink(); alias.symlink_to(os.path.relpath(translated(target), alias.parent))
    replacements = []
    for old,new in moves.items():
        replacements.extend([(str(old),str(new)), (str(old.relative_to(ROOT.parent)),str(new.relative_to(ROOT.parent)))])
    replacements.sort(key=lambda kv: -len(kv[0]))
    def rewrite(value):
        if isinstance(value, str):
            for old,new in replacements: value=value.replace(old,new)
        elif isinstance(value, dict): value={k:rewrite(v) for k,v in value.items()}
        elif isinstance(value, list): value=[rewrite(v) for v in value]
        return value
    for file in root.rglob('*.json'):
        if 'migrations' in file.parts: continue
        obj=json.loads(file.read_text()); changed=rewrite(obj)
        if obj!=changed: dump_json(file,changed)
    import torch
    for file in (root/'train').rglob('*.pt'):
        ckpt=torch.load(file,map_location='cpu',weights_only=False)
        changed=rewrite(ckpt['args'])
        if changed!=ckpt['args']:
            ckpt['args']=changed; torch.save(ckpt,file)
    for old, meta in info.items():
        new=moves[old]
        dump_json(new/'migration.json', {'original_directory': str(old), 'directory':str(new), **meta})
        for name in ['run_args.json','prepare_args.json']:
            path=new/name
            if path.exists():
                obj=json.loads(path.read_text()); effective=obj.get('inference',obj)
                effective.update(**meta,run_id=new.name,run_dir=str(new))
                if 'run_name' in effective: effective['legacy_run_name']=effective.pop('run_name')
                dump_json(path,obj)
        if not (new/'run.log').exists():
            content='Migrated legacy result; original console log was not captured.\n'
            for name in ['history.jsonl','metrics.json','stats.json','manifest.json']:
                if (new/name).exists(): content+=(new/name).read_text();break
            (new/'run.log').write_text(content)
    for doc,body in documents.items():
        doc.write_text(rewrite(body))
    archive=root/'migrations'/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    archive.mkdir(parents=True,exist_ok=False)
    dump_json(archive/'manifest.json',{str(k):str(v) for k,v in moves.items()})
    # Remaining workflow-level files are archived, not mixed into experiment folders.
    for category in ['train','test','data','stats','visualize','compare']:
        for group in list((root/category).glob('[0-9]*')):
            for directory in sorted(group.rglob('*'),key=lambda p:len(p.parts),reverse=True):
                if directory.is_dir() and not any(directory.iterdir()): directory.rmdir()
            if any(group.iterdir()):
                dest=archive/'legacy_workflows'/category/group.name
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(group,dest)
            else: group.rmdir()
    lines=['# 输出目录索引','', '每个时间戳对应一次独立调用；旧名称和原配置记录在各目录的 migration.json / run_args.json。', '', '| 类别 | 阵列 | 方法 | 目录 |','|---|---|---|---|']
    for old,meta in info.items():
        new=moves[old];rel=new.relative_to(root)
        lines.append(f'| {new.relative_to(root).parts[0]} | {meta["array"] if "data"!=new.relative_to(root).parts[0] else "共享"} | {meta["method"]} | [{new.name}]({rel}) |')
    (root/'OUTPUTS_INDEX.md').write_text('\n'.join(lines)+'\n')
    print(f'Migrated {len(info)} experiments; mapping: {archive}/manifest.json')


if __name__=='__main__': main()
