"""Build one Denver-compatible split or a front-facing vertical-wall Munich dataset."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from multipath.common import dump_json
from multipath.data.physics import directions
from multipath.data.storage import prepare_records


def read_rows(src):
    shard = None
    for line in (src/'index.jsonl').read_text().splitlines():
        m = json.loads(line)
        if m['shard'] != shard:
            shard = m['shard']
            with np.load(src/shard) as data:
                raw, offsets = data['raw'], data['offsets']
        i = m['row']
        yield m, raw[offsets[i]:offsets[i+1]]


def mesh_hits(rows):
    import sionna.rt as rt
    import mitsuba as mi
    scene = rt.load_scene(rows[0][0]['source'], merge_shapes=True)
    tx = np.array(rows[0][0]['tx'])
    points = np.concatenate([r[r[:,7]==0,8:11] for m,r in rows])
    delta = points-tx
    unit = delta/np.linalg.norm(delta, axis=1, keepdims=True)
    hit = scene.mi_scene.ray_intersect(mi.Ray3f(mi.Point3f(*tx.tolist()), mi.Vector3f(*unit.T)))
    err = np.linalg.norm(hit.p.numpy().T-points, axis=1)
    good = hit.is_valid().numpy() & (err < .01)
    return np.column_stack((hit.n.numpy().T, hit.prim_index.numpy(), good))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('mode', choices=['general','2d','3d'])
    a = p.parse_args()
    src, out = a.source, a.output
    meta = json.loads((src/'manifest.json').read_text())
    rows = list(read_rows(src))
    sensing = a.mode != 'general'
    scenario = 'munich_'+a.mode if sensing else 'munich'
    fields = meta['raw_fields'][8:]
    stats = Counter()
    if sensing:
        hits = mesh_hits(rows)
        fields += ['normal_x','normal_y','normal_z','mesh_triangle_id']

    def records():
        offset = 0
        for m, raw in rows:
            if not sensing:
                yield dict(m, raw=raw)
                continue
            if stats['kept'] == 5000:
                break
            refl = raw[:,7]==0
            count = int(refl.sum())
            surface = np.zeros((len(raw),5))
            surface[:,3] = -1
            surface[refl] = hits[offset:offset+count]
            offset += count
            front = directions(raw)[:,0]>=0
            wall = (surface[:,4]==1) & (abs(surface[:,2])<1e-5)
            keep = front & (~refl | wall)
            stats['back_rays'] += int(sum(~front))
            stats['unverified_front_hits'] += int(sum(front & refl & (surface[:,4]==0)))
            stats['nonvertical_front_hits'] += int(sum(front & refl & (surface[:,4]==1) & ~wall))
            if a.mode=='2d':
                if abs(m['rx'][2]-m['tx'][2])>1e-4:
                    stats['height_mismatch'] += 1
                    continue
                keep &= ~refl | (abs(raw[:,10]-m['tx'][2])<.001)
            if not keep.any():
                stats['empty'] += 1
                continue
            selected = np.column_stack((raw, surface[:,:4]))[keep]
            stats['kept'] += 1
            yield dict(m, raw=selected, scenario=scenario, source_id=m['id'],
                       id=m['id'].replace('munich/', scenario+'/'),
                       pathloss_db=float(-10*np.log10(sum(10**((selected[:,2]-m['tx_power_dbm'])/10)))))

    result = prepare_records(records(), [scenario], out, split_mode='ue-random',
                             split_ratios=(.7,.1,.2), split_seed=42, source_adapter='sionna_rt',
                             extra_fields=fields, path_sector='all')
    for k in ['angle_convention','gain_convention']:
        result[k] = meta[k]
    if sensing:
        result['notes'] = 'Front LOS and front single reflections on vertical faces. Mesh hit within 1 cm of interaction, abs(normal_z)<1e-5. Triangle ID local to merged shape. LOS normal zero and triangle -1. source_id links unfiltered rays.'
    result.update(source_dir=str(src.resolve()), view=a.mode, filtering=dict(stats))
    dump_json(out/'manifest.json', result)
    print(out, result['split_counts'], stats)
    assert result['stored_links']==(5000 if sensing else 2000)


if __name__ == '__main__':
    main()
