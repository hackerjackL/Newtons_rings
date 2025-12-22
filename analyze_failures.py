#!/usr/bin/env python3
"""
Analyze failure cases (blank images) in the dataset.
"""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

if len(sys.argv) > 1:
    labels_dir = Path(sys.argv[1]) / 'labels'
else:
    labels_dir = Path('out/vis512_v4_publication_mini/labels')

failures = defaultdict(list)

for jsonl_file in sorted(labels_dir.glob('*.jsonl')):
    split_name = jsonl_file.stem
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            
            # Check measurability
            meas = sample.get('fringe_gt', {}).get('measurability', {})
            bin_name = meas.get('bin', 'unknown')
            rings = sample.get('fringe_gt', {}).get('rings_in_fov', [])
            n_rings = len(rings) if isinstance(rings, list) else 0
            
            # Failure criteria: unmeasurable or very few rings
            if bin_name == 'unmeasurable' or n_rings < 3:
                sp = sample.get('sim_params', {})
                failures[split_name].append({
                    'index': sample.get('index', -1),
                    'n_rings': n_rings,
                    'bin': bin_name,
                    'visibility': float(sp.get('visibility', 0)),
                    'v_eff_p50': float(meas.get('visibility_eff', {}).get('p50', 0)) if meas.get('visibility_eff') else 0,
                    'photons_per_pixel': float(sp.get('photons_per_pixel', 0)),
                    'blur_sigma_px': float(sp.get('blur_sigma_px', 0)),
                    'fwhm_nm': float(sp.get('light_spectrum_meta', {}).get('fwhm_nm', 0)) if sp.get('light_spectrum_meta') else 0,
                })

print('='*120)
print('                           FAILURE CASE ANALYSIS')
print('='*120)
print()

for split_name in sorted(failures.keys()):
    fails = failures[split_name]
    if not fails:
        continue
    
    print(f'{split_name}: {len(fails)} failures')
    for f in fails[:3]:  # Show first 3
        print(f'  Index {f["index"]:03d}: rings={f["n_rings"]}, bin={f["bin"]}, '
              f'vis={f["visibility"]:.3f}, v_eff={f["v_eff_p50"]:.3f}, '
              f'ppp={f["photons_per_pixel"]:.0f}, blur={f["blur_sigma_px"]:.2f}')
    if len(fails) > 3:
        print(f'  ... and {len(fails)-3} more')
    print()
