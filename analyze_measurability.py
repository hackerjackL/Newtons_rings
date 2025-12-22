#!/usr/bin/env python3
"""
Analyze measurability distribution across all splits in a v3/v4 dataset.
"""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

# 支持命令行参数指定目录
if len(sys.argv) > 1:
    labels_dir = Path(sys.argv[1]) / 'labels'
else:
    labels_dir = Path('out/vis512_v4_publication_mini/labels')

results = {}
for jsonl_file in sorted(labels_dir.glob('*.jsonl')):
    split_name = jsonl_file.stem
    samples = []
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line.strip()))
    
    # 统计 measurability bin
    meas_bins = defaultdict(int)
    visibility_list = []
    coherence_len_list = []
    fwhm_list = []
    v_eff_p50_list = []
    rings_in_fov_count = []
    blur_list = []
    ppp_list = []
    
    for s in samples:
        fg = s.get('fringe_gt', {}) or {}
        meas = fg.get('measurability', {}) or {}
        bin_name = meas.get('bin', 'unknown')
        meas_bins[bin_name] += 1
        
        ve = meas.get('visibility_eff', {}) or {}
        if ve.get('p50') is not None:
            v_eff_p50_list.append(float(ve['p50']))
        
        rif = fg.get('rings_in_fov', [])
        rings_in_fov_count.append(len(rif) if isinstance(rif, list) else 0)
        
        sp = s.get('sim_params', {}) or {}
        visibility_list.append(float(sp.get('visibility', np.nan)))
        blur_list.append(float(sp.get('blur_sigma_px', 0.0)))
        ppp_list.append(float(sp.get('photons_per_pixel', 0.0)))
        
        lsm = sp.get('light_spectrum_meta', {}) or {}
        cl = lsm.get('coherence_length_m')
        if cl is not None and np.isfinite(float(cl)):
            coherence_len_list.append(float(cl) * 1e6)  # 转换为微米
        fwhm_nm = lsm.get('fwhm_nm')
        if fwhm_nm is not None:
            fwhm_list.append(float(fwhm_nm))
    
    n = len(samples)
    results[split_name] = {
        'n': n,
        'meas_bins': dict(meas_bins),
        'visibility_mean': float(np.nanmean(visibility_list)) if visibility_list else None,
        'visibility_min': float(np.nanmin(visibility_list)) if visibility_list else None,
        'v_eff_p50_mean': float(np.mean(v_eff_p50_list)) if v_eff_p50_list else None,
        'v_eff_p50_min': float(np.min(v_eff_p50_list)) if v_eff_p50_list else None,
        'coherence_um_mean': float(np.mean(coherence_len_list)) if coherence_len_list else None,
        'coherence_um_min': float(np.min(coherence_len_list)) if coherence_len_list else None,
        'fwhm_nm_mean': float(np.mean(fwhm_list)) if fwhm_list else None,
        'fwhm_nm_max': float(np.max(fwhm_list)) if fwhm_list else None,
        'rings_in_fov_mean': float(np.mean(rings_in_fov_count)) if rings_in_fov_count else None,
        'blur_mean': float(np.mean(blur_list)) if blur_list else None,
        'ppp_mean': float(np.mean(ppp_list)) if ppp_list else None,
    }

print('='*120)
print('                                   MEASURABILITY ANALYSIS BY SPLIT')
print('='*120)
print(f'{"Split":<40} {"N":>3} {"good":>4} {"med":>4} {"weak":>4} {"unmeas":>6} | {"V_eff":>7} {"Vis":>5} {"Lc(um)":>8} {"FWHM":>6} {"blur":>5} {"ppp":>6}')
print('-'*120)

ordered = ['train', 'val', 'test_iid'] + [k for k in sorted(results.keys()) if k.startswith('test_ood')]
for sp_name in ordered:
    if sp_name not in results:
        continue
    r = results[sp_name]
    mb = r['meas_bins']
    v_eff = r['v_eff_p50_mean']
    vis = r['visibility_mean']
    lc = r['coherence_um_mean']
    fwhm = r['fwhm_nm_mean']
    blur = r['blur_mean']
    ppp = r['ppp_mean']
    print(f'{sp_name:<40} {r["n"]:>3} {mb.get("good",0):>4} {mb.get("medium",0):>4} {mb.get("weak",0):>4} {mb.get("unmeasurable",0):>6} | {v_eff if v_eff else 0:>7.3f} {vis if vis else 0:>5.2f} {lc if lc else 0:>8.1f} {fwhm if fwhm else 0:>6.1f} {blur if blur else 0:>5.2f} {ppp if ppp else 0:>6.0f}')

print('='*120)
print()
print('【图例 LEGEND】')
print('  V_eff: 条纹有效可见度中位数 (visibility × coherence decay) - 决定条纹是否可测')
print('  Vis:   原始visibility参数 (未计入相干衰减)')
print('  Lc:    相干长度(微米) - 越大越接近单色，条纹越清晰')
print('  FWHM:  光谱带宽(nm) - 越小越单色')
print('  blur:  PSF模糊(px) - 越大越模糊')
print('  ppp:   每像素光子数 - 越小噪声越大')
print()
print('【可测性分箱阈值 MEASURABILITY BINS】 (基于 V_eff_p50)')
print('  good: >= 0.25  |  medium: >= 0.10  |  weak: >= 0.03  |  unmeasurable: < 0.03')
print()
print('='*120)
print('                                      诊断结论 DIAGNOSIS')
print('='*120)

# 诊断
total_good = sum(r['meas_bins'].get('good', 0) for r in results.values())
total_medium = sum(r['meas_bins'].get('medium', 0) for r in results.values())
total_weak = sum(r['meas_bins'].get('weak', 0) for r in results.values())
total_unmeas = sum(r['meas_bins'].get('unmeasurable', 0) for r in results.values())
total = total_good + total_medium + total_weak + total_unmeas

print(f'总样本: {total}')
print(f'  good:         {total_good:>4} ({100*total_good/total:>5.1f}%) - 条纹清晰可测')
print(f'  medium:       {total_medium:>4} ({100*total_medium/total:>5.1f}%) - 条纹可测但对比度一般')
print(f'  weak:         {total_weak:>4} ({100*total_weak/total:>5.1f}%) - 条纹很弱，容易失败')
print(f'  unmeasurable: {total_unmeas:>4} ({100*total_unmeas/total:>5.1f}%) - 条纹几乎不可测')
print()

# IID vs OOD
iid_splits = ['train', 'val', 'test_iid']
ood_splits = [k for k in results.keys() if k.startswith('test_ood')]

iid_good = sum(results[s]['meas_bins'].get('good', 0) for s in iid_splits if s in results)
iid_total = sum(results[s]['n'] for s in iid_splits if s in results)
ood_good = sum(results[s]['meas_bins'].get('good', 0) for s in ood_splits if s in results)
ood_total = sum(results[s]['n'] for s in ood_splits if s in results)

print(f'IID (train/val/test_iid):  {iid_good}/{iid_total} good ({100*iid_good/iid_total:.1f}%)')
print(f'OOD (all test_ood_*):      {ood_good}/{ood_total} good ({100*ood_good/ood_total:.1f}%)')
print()

# 找出最差的 splits
print('最困难的 splits (unmeasurable 最多):')
by_unmeas = sorted(results.items(), key=lambda x: x[1]['meas_bins'].get('unmeasurable', 0), reverse=True)[:5]
for name, r in by_unmeas:
    print(f'  {name}: {r["meas_bins"].get("unmeasurable", 0)}/{r["n"]} unmeasurable, V_eff={r["v_eff_p50_mean"]:.4f}, Lc={r["coherence_um_mean"]:.1f}um')

print()
print('【根因分析 ROOT CAUSE】')
# Check coherence length vs rings
for sp_name in ['train', 'test_ood_light_bandwidth_broad']:
    if sp_name not in results:
        continue
    r = results[sp_name]
    lc = r['coherence_um_mean']
    rings = r['rings_in_fov_mean']
    if lc and rings:
        # Typical ring spacing at m=20 with R=0.1m, lambda=550nm, pixel=3.45um: 
        # r_m = sqrt(m*lambda*R/n) ~ sqrt(20*550e-9*0.1) ~ 1mm ~ 300px
        # OPD at ring m: 2nt ~ m*lambda ~ 20*550nm = 11um
        print(f'  {sp_name}: 相干长度 Lc={lc:.1f}um, 平均视场内条纹数={rings:.0f}')
        # If OPD >> Lc, fringes wash out
        # OPD ~ m * lambda, for m=rings, OPD ~ rings * 550nm
        opd_est = rings * 0.55  # rough estimate in um
        print(f'    估计最大OPD ~ {opd_est:.1f}um, Lc/OPD比值 ~ {lc/opd_est:.2f}')
        if lc/opd_est < 2:
            print(f'    [WARNING] 相干长度不足以支持视场内高阶条纹！')
