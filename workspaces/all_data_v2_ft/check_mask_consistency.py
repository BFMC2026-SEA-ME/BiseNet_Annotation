#!/usr/bin/env python3
"""
도메인 간 마스크 픽셀 비율 일관성 진단.
각 도메인에서 샘플을 추출해 lane pixel 비율과 클래스별 비율을 계산한다.

사용법:
  python3 check_mask_consistency.py \
      --mask_dirs DIR1 DIR2 ... \
      --names     NAME1 NAME2 ...
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


def analyze_domain(mask_dir: Path, n_sample: int = 50, n_classes: int = 3) -> dict:
    masks = sorted(mask_dir.glob('*.png'))
    if len(masks) > n_sample:
        random.seed(42)
        masks = random.sample(masks, n_sample)
    if not masks:
        return None

    lane_ratios  = []
    class_ratios = {c: [] for c in range(n_classes)}
    resolutions  = []

    for mpath in masks:
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        h, w  = mask.shape
        total = h * w
        resolutions.append((h, w))
        for cls in class_ratios:
            class_ratios[cls].append((mask == cls).sum() / total)
        lane_ratios.append((mask > 0).sum() / total)

    if not resolutions:
        return None

    avg_h = int(np.mean([r[0] for r in resolutions]))
    avg_w = int(np.mean([r[1] for r in resolutions]))
    result = {
        'resolution': f'{avg_h}x{avg_w}',
        'lane_pct':   float(np.mean(lane_ratios)) * 100,
        'n_masks':    len(lane_ratios),
    }
    for c in range(n_classes):
        result[f'cls{c}_pct'] = float(np.mean(class_ratios[c])) * 100
    return result


def main():
    parser = argparse.ArgumentParser(description='도메인 간 마스크 픽셀 비율 진단')
    parser.add_argument('--mask_dirs', nargs='+', required=True, help='마스크 디렉토리 목록')
    parser.add_argument('--names',     nargs='+', default=None,  help='도메인 이름 목록 (생략 시 디렉토리명)')
    parser.add_argument('--n_sample',  type=int,  default=50,    help='도메인당 샘플링 수')
    parser.add_argument('--n_classes', type=int,  default=3,     help='클래스 수')
    args = parser.parse_args()

    names = args.names or [Path(d).name for d in args.mask_dirs]
    if len(names) != len(args.mask_dirs):
        parser.error('--names 개수가 --mask_dirs 개수와 다름')

    results = {}
    for name, d in zip(names, args.mask_dirs):
        r = analyze_domain(Path(d), args.n_sample, args.n_classes)
        if r is None:
            print(f'  경고: {d} 에서 마스크를 찾을 수 없음')
            continue
        results[name] = r

    if not results:
        print('진단할 도메인이 없습니다.')
        return

    # ── 표 출력 ──
    col_w   = max(len(n) for n in results) + 2
    cls_hdr = '  '.join(f'{"cls"+str(c)+"%":>7}' for c in range(args.n_classes))
    header  = f'{"도메인":<{col_w}}  {"평균해상도":<14}  {"lane%":>7}  {cls_hdr}  {"샘플수":>5}'
    sep     = '─' * len(header)
    print(f'\n{sep}')
    print(header)
    print(sep)
    for name, r in results.items():
        cls_str = '  '.join(f'{r[f"cls{c}_pct"]:>6.2f}%' for c in range(args.n_classes))
        print(f'{name:<{col_w}}  {r["resolution"]:<14}  '
              f'{r["lane_pct"]:>6.2f}%  {cls_str}  {r["n_masks"]:>5}')
    print(sep)

    # ── lane% max/min ratio 경고 ──
    lane_vals = [r['lane_pct'] for r in results.values()]
    max_lane  = max(lane_vals)
    min_lane  = min(lane_vals)
    if min_lane > 0:
        ratio = max_lane / min_lane
        if ratio > 1.5:
            print(f'\n⚠️  도메인 간 lane pixel 비율이 1.5x 이상 차이남 (max/min = {ratio:.2f})')
            print(f'    → mask thickness 또는 해상도 보정 필요')
    print()


if __name__ == '__main__':
    main()
