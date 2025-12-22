#!/usr/bin/env python3
"""
Comprehensive difficulty evaluation for Newton's Rings dataset.
Evaluates from perspectives of: AI scientists, physicists, optoelectronic engineers, CV engineers, and academicians.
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

# Collect statistics
stats = defaultdict(lambda: {
    'samples': [],
    'fringe_counts': [],
    'ring_spacings_px': [],  # 相邻条纹间距（像素）
    'min_spacings': [],  # 最小间距（最密区域）
    'visibility_eff': [],
    'photons_per_pixel': [],
    'read_noise_e': [],
    'blur_sigma_px': [],
    'snr_estimate': [],
})

for jsonl_file in sorted(labels_dir.glob('*.jsonl')):
    split_name = jsonl_file.stem
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line in f:
            sample = json.loads(line.strip())
            stats[split_name]['samples'].append(sample)
            
            # Fringe count in FOV
            rings = sample.get('fringe_gt', {}).get('rings_in_fov', [])
            n_rings = len(rings) if isinstance(rings, list) else 0
            stats[split_name]['fringe_counts'].append(n_rings)
            
            # Ring spacing analysis
            if isinstance(rings, list) and len(rings) >= 2:
                radii = [r.get('r_eq_px', 0) for r in rings if isinstance(r, dict)]
                if len(radii) >= 2:
                    radii = sorted(radii)
                    spacings = [radii[i+1] - radii[i] for i in range(len(radii)-1)]
                    stats[split_name]['ring_spacings_px'].extend(spacings)
                    if spacings:
                        stats[split_name]['min_spacings'].append(min(spacings))
            
            # Visibility and SNR
            meas = sample.get('fringe_gt', {}).get('measurability', {})
            ve = meas.get('visibility_eff', {})
            if ve and ve.get('p50'):
                stats[split_name]['visibility_eff'].append(float(ve['p50']))
            
            sp = sample.get('sim_params', {})
            ppp = float(sp.get('photons_per_pixel', 0))
            rn = float(sp.get('read_noise_e', 0))
            blur = float(sp.get('blur_sigma_px', 0))
            
            stats[split_name]['photons_per_pixel'].append(ppp)
            stats[split_name]['read_noise_e'].append(rn)
            stats[split_name]['blur_sigma_px'].append(blur)
            
            # SNR estimate: sqrt(photons) / read_noise (rough)
            if ppp > 0 and rn > 0:
                snr = np.sqrt(ppp) / (rn + 1e-6)
                stats[split_name]['snr_estimate'].append(snr)

print('='*120)
print('                    COMPREHENSIVE DIFFICULTY EVALUATION')
print('='*120)
print()

# Key metrics for CNN/ViT/ResNet training
print('【关键指标：视觉模型训练可行性】')
print('-'*120)
print(f'{"Split":<30} {"N":>3} {"Fringes":>8} {"MinSpacing":>10} {"V_eff":>7} {"SNR":>6} {"Blur":>6} {"Difficulty":>12}')
print('-'*120)

for split_name in ['train', 'val', 'test_iid'] + sorted([k for k in stats.keys() if k.startswith('test_ood')]):
    if split_name not in stats or not stats[split_name]['samples']:
        continue
    
    s = stats[split_name]
    n = len(s['samples'])
    
    # Average metrics
    avg_fringes = np.mean(s['fringe_counts']) if s['fringe_counts'] else 0
    avg_min_spacing = np.mean(s['min_spacings']) if s['min_spacings'] else 0
    avg_v_eff = np.mean(s['visibility_eff']) if s['visibility_eff'] else 0
    avg_snr = np.mean(s['snr_estimate']) if s['snr_estimate'] else 0
    avg_blur = np.mean(s['blur_sigma_px']) if s['blur_sigma_px'] else 0
    
    # Difficulty assessment
    difficulty_score = 0
    difficulty_reasons = []
    
    # 1. Fringe density (too many fringes = hard to distinguish)
    if avg_fringes > 25:
        difficulty_score += 2
        difficulty_reasons.append('高密度')
    elif avg_fringes > 15:
        difficulty_score += 1
        difficulty_reasons.append('中密度')
    
    # 2. Minimum spacing (too close = aliasing/confusion)
    if avg_min_spacing < 3.0:
        difficulty_score += 3
        difficulty_reasons.append('极密')
    elif avg_min_spacing < 5.0:
        difficulty_score += 2
        difficulty_reasons.append('很密')
    elif avg_min_spacing < 8.0:
        difficulty_score += 1
        difficulty_reasons.append('较密')
    
    # 3. Visibility
    if avg_v_eff < 0.15:
        difficulty_score += 3
        difficulty_reasons.append('低可见度')
    elif avg_v_eff < 0.25:
        difficulty_score += 2
        difficulty_reasons.append('中可见度')
    
    # 4. SNR
    if avg_snr < 5.0:
        difficulty_score += 2
        difficulty_reasons.append('低SNR')
    elif avg_snr < 10.0:
        difficulty_score += 1
        difficulty_reasons.append('中SNR')
    
    # 5. Blur
    if avg_blur > 3.0:
        difficulty_score += 2
        difficulty_reasons.append('强模糊')
    elif avg_blur > 1.5:
        difficulty_score += 1
        difficulty_reasons.append('中模糊')
    
    # Difficulty level
    if difficulty_score >= 6:
        diff_level = '极难'
    elif difficulty_score >= 4:
        diff_level = '困难'
    elif difficulty_score >= 2:
        diff_level = '中等'
    else:
        diff_level = '容易'
    
    print(f'{split_name:<30} {n:>3} {avg_fringes:>8.1f} {avg_min_spacing:>10.2f} {avg_v_eff:>7.3f} {avg_snr:>6.1f} {avg_blur:>6.2f} {diff_level:>12} ({", ".join(difficulty_reasons) if difficulty_reasons else "良好"})')

print()
print('='*120)
print('【多学科视角评估】')
print('='*120)
print()

# Physics perspective
print('1. 物理学家视角：')
train_stats = stats.get('train', {})
if train_stats.get('min_spacings'):
    avg_min_sp = np.mean(train_stats['min_spacings'])
    print(f'   - 最小条纹间距: {avg_min_sp:.2f} px')
    print(f'   - 评估: {"[WARNING] 间距过小，可能导致空间混叠" if avg_min_sp < 5.0 else "[OK] 间距合理"}')
if train_stats.get('fringe_counts'):
    avg_fc = np.mean(train_stats['fringe_counts'])
    print(f'   - 平均视场内条纹数: {avg_fc:.1f}')
    print(f'   - 评估: {"[WARNING] 条纹过密，高阶条纹可能不可分辨" if avg_fc > 20 else "[OK] 条纹密度合理"}')
print()

# AI/ML perspective
print('2. AI科学家视角：')
print('   - CNN/ViT/ResNet 训练可行性：')
if train_stats.get('visibility_eff'):
    avg_ve = np.mean(train_stats['visibility_eff'])
    if avg_ve >= 0.4:
        print(f'     [OK] 可见度良好 (V_eff={avg_ve:.3f})，模型可学习到有效特征')
    elif avg_ve >= 0.25:
        print(f'     [WARNING] 可见度中等 (V_eff={avg_ve:.3f})，可能需要数据增强或更强的模型')
    else:
        print(f'     [ERROR] 可见度过低 (V_eff={avg_ve:.3f})，模型可能难以学习')
print()

# Computer Vision perspective
print('3. 计算机视觉工程师视角：')
if train_stats.get('min_spacings'):
    avg_min_sp = np.mean(train_stats['min_spacings'])
    print(f'   - 最小像素间距: {avg_min_sp:.2f} px')
    if avg_min_sp < 2.0:
        print('     [ERROR] 严重混叠风险：相邻条纹在像素级难以区分')
    elif avg_min_sp < 4.0:
        print('     [WARNING] 混叠风险：需要亚像素级精度才能区分')
    else:
        print('     [OK] 像素级可分辨：标准CNN可以处理')
if train_stats.get('snr_estimate'):
    avg_snr = np.mean(train_stats['snr_estimate'])
    print(f'   - 估计SNR: {avg_snr:.1f}')
    if avg_snr < 5:
        print('     [ERROR] SNR过低：噪声会严重干扰特征提取')
    elif avg_snr < 10:
        print('     [WARNING] SNR中等：可能需要噪声鲁棒性训练')
    else:
        print('     [OK] SNR良好：噪声影响可控')
print()

# Optoelectronic perspective
print('4. 光电学家视角：')
if train_stats.get('photons_per_pixel'):
    avg_ppp = np.mean(train_stats['photons_per_pixel'])
    print(f'   - 平均光子数/像素: {avg_ppp:.0f}')
    if avg_ppp < 500:
        print('     [WARNING] 光子数偏低：量子噪声明显')
    else:
        print('     [OK] 光子数充足：量子噪声可控')
if train_stats.get('blur_sigma_px'):
    avg_blur = np.mean(train_stats['blur_sigma_px'])
    print(f'   - 平均模糊: {avg_blur:.2f} px')
    if avg_blur > 2.0:
        print('     [WARNING] 模糊较强：可能影响高频特征')
    else:
        print('     [OK] 模糊可控：不影响主要特征')
print()

# Academician perspective
print('5. 院士级综合评估：')
print('   - 数据集设计合理性：')
all_train_fringes = train_stats.get('fringe_counts', [])
if all_train_fringes:
    max_fringes = max(all_train_fringes)
    min_fringes = min(all_train_fringes)
    print(f'     条纹数范围: {min_fringes}-{max_fringes}')
    if max_fringes > 30:
        print('     [WARNING] 建议：减少最大条纹数至20-25，避免过度密集')
    
all_train_spacings = train_stats.get('min_spacings', [])
if all_train_spacings:
    min_spacing = min(all_train_spacings)
    print(f'     最小间距: {min_spacing:.2f} px')
    if min_spacing < 3.0:
        print('     [ERROR] 严重问题：最小间距过小，建议提高至 >= 5.0 px')
    elif min_spacing < 5.0:
        print('     [WARNING] 建议：提高最小间距至 >= 5.0 px，确保像素级可分辨')

print()
print('='*120)
print('【改进建议】')
print('='*120)
print()

# Recommendations
issues = []
if train_stats.get('min_spacings'):
    if min(train_stats['min_spacings']) < 5.0:
        issues.append('最小条纹间距过小（< 5px）')
if train_stats.get('fringe_counts'):
    if max(train_stats['fringe_counts']) > 25:
        issues.append('最大条纹数过多（> 25）')
if train_stats.get('visibility_eff'):
    if np.mean(train_stats['visibility_eff']) < 0.3:
        issues.append('平均可见度偏低（< 0.3）')

if issues:
    print('发现的问题：')
    for i, issue in enumerate(issues, 1):
        print(f'  {i}. {issue}')
    print()
    print('建议的配置调整：')
    print('  1. 增加 constraints.fringe_count_max 限制（如：30 → 20）')
    print('  2. 增加 constraints.r_px_min（如：15 → 20），确保内圈有足够空间')
    print('  3. 提高 params.visibility.min（如：0.6 → 0.7），确保对比度')
    print('  4. 考虑增加 params.photons_per_pixel.min（如：500 → 800），提高SNR')
else:
    print('[OK] 数据集难度适中，适合CNN/ViT/ResNet训练')

print()
