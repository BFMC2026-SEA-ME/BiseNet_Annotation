#!/usr/bin/env python3
"""
전체 데이터셋 준비 스크립트

우리 어노테이션(images/ + annotations/)과 BFMC Roboflow 데이터(train_bfmc/)를
하나의 dataset/ 폴더로 합칩니다.

출력 구조:
  dataset/
  ├── train/
  │   ├── images/
  │   └── masks/
  └── val/
      ├── images/
      └── masks/

사용법:
  python3 prepare_dataset.py              # 3-class
  python3 prepare_dataset.py --binary     # 2-class
"""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


LANE_HALF_WIDTH = 8   # centerline 확장 반폭 (px), 유효 차선 폭 = 2×이 값 ≈ 15px

# BFMC 카테고리 매핑: line(4)→1, intersection(2)→2, 나머지→무시
BFMC_CAT_MAP = {4: 1, 2: 2}


def _fill_centerline(mask: np.ndarray, pts, cls: int, half_width: int) -> None:
    """centerline points를 양방향으로 half_width만큼 확장해 fillPoly로 채운다."""
    pts = np.array(pts, dtype=np.float32)
    n = len(pts)
    left, right = [], []
    for i in range(n):
        if i == 0:
            d = pts[1] - pts[0]
        elif i == n - 1:
            d = pts[-1] - pts[-2]
        else:
            d = pts[i + 1] - pts[i - 1]
        length = np.hypot(d[0], d[1]) + 1e-6
        nx, ny = -d[1] / length, d[0] / length
        left.append(pts[i] + np.array([nx, ny]) * half_width)
        right.append(pts[i] - np.array([nx, ny]) * half_width)
    polygon = np.array(left + right[::-1], dtype=np.int32)
    cv2.fillPoly(mask, [polygon], color=cls)


# ── 우리 어노테이션 → 마스크 ──────────────────────────────────────────────────
def process_our_data(images_dir: Path, ann_dir: Path,
                     out_train: Path, out_val: Path,
                     val_ratio: float, binary: bool, half_width: int):
    samples = []
    for ann_path in sorted(ann_dir.glob('*.json')):
        img_path = images_dir / f'{ann_path.stem}.jpg'
        if not img_path.exists():
            img_path = images_dir / f'{ann_path.stem}.png'
        if img_path.exists():
            samples.append((img_path, ann_path))

    if not samples:
        print('  [우리 데이터] 샘플 없음, 스킵')
        return 0, 0

    random.shuffle(samples)
    val_n = max(1, int(len(samples) * val_ratio))
    val_samples   = samples[:val_n]
    train_samples = samples[val_n:]

    for split, split_samples, out in [('train', train_samples, out_train),
                                       ('val',   val_samples,   out_val)]:
        (out / 'images').mkdir(parents=True, exist_ok=True)
        (out / 'masks').mkdir(parents=True, exist_ok=True)

        for img_path, ann_path in tqdm(split_samples, desc=f'  우리 데이터 [{split}]'):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            with open(ann_path) as f:
                ann = json.load(f)

            items = ann.get('annotations') or \
                    [{'class': 1, 'points': p} for p in ann.get('lanes', [])]

            mask = np.zeros((h, w), dtype=np.uint8)
            for item in items:
                cls = 1 if binary else item.get('class', 1)
                pts = item.get('points', [])
                if len(pts) < 2:
                    continue
                _fill_centerline(mask, pts, cls, half_width)

            stem = img_path.stem
            cv2.imwrite(str(out / 'images' / f'{stem}.jpg'), img)
            cv2.imwrite(str(out / 'masks'  / f'{stem}.png'), mask)

    return len(train_samples), len(val_samples)


# ── BFMC COCO → 마스크 ────────────────────────────────────────────────────────
def process_bfmc_data(bfmc_root: Path, out_train: Path, out_val: Path, binary: bool):
    total_train = total_val = 0

    for src_split, out in [('train', out_train), ('valid', out_val)]:
        coco_json  = bfmc_root / src_split / '_annotations.coco.json'
        images_dir = bfmc_root / src_split
        if not coco_json.exists():
            print(f'  [BFMC {src_split}] JSON 없음, 스킵')
            continue

        (out / 'images').mkdir(parents=True, exist_ok=True)
        (out / 'masks').mkdir(parents=True, exist_ok=True)

        with open(coco_json, encoding='utf-8') as f:
            coco = json.load(f)

        id_to_img = {img['id']: img for img in coco['images']}
        img_anns: dict = defaultdict(list)
        for ann in coco['annotations']:
            img_anns[ann['image_id']].append(ann)

        name_counter: dict = defaultdict(int)
        count = 0

        for img_id, img_info in tqdm(id_to_img.items(), desc=f'  BFMC [{src_split}]'):
            src_img = images_dir / img_info['file_name']
            if not src_img.exists():
                continue

            raw_name = img_info.get('extra', {}).get('name', img_info['file_name'])
            base = Path(raw_name).stem
            idx  = name_counter[base]
            name_counter[base] += 1
            stem = f'{base}_bfmc_{idx}'

            h, w = img_info['height'], img_info['width']
            anns = img_anns.get(img_id, [])

            mask = np.zeros((h, w), dtype=np.uint8)
            for cls_draw in [1, 2]:
                for ann in anns:
                    cls = BFMC_CAT_MAP.get(ann['category_id'])
                    if cls is None:
                        continue
                    if binary:
                        cls = 1
                    if cls != cls_draw:
                        continue
                    for seg in ann.get('segmentation', []):
                        if len(seg) < 6:
                            continue
                        pts = np.array(seg, dtype=np.float32).reshape(-1, 2).astype(np.int32)
                        cv2.fillPoly(mask, [pts], color=cls)

            shutil.copy(src_img, out / 'images' / f'{stem}.jpg')
            cv2.imwrite(str(out / 'masks' / f'{stem}.png'), mask)
            count += 1

        if src_split == 'train':
            total_train = count
        else:
            total_val = count

    return total_train, total_val


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images',    default='./images',      help='우리 이미지 디렉토리')
    parser.add_argument('--ann',       default='./annotations', help='우리 어노테이션 JSON 디렉토리')
    parser.add_argument('--bfmc',      default='./train_bfmc',  help='BFMC Roboflow 데이터 디렉토리')
    parser.add_argument('--output',    default='./dataset',     help='출력 루트 디렉토리')
    parser.add_argument('--binary',    action='store_true',     help='2-class (정지선→차선 통합)')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--half_width', type=int,   default=LANE_HALF_WIDTH)
    args = parser.parse_args()

    out_train = Path(args.output) / 'train'
    out_val   = Path(args.output) / 'val'
    mode      = '2-class (binary)' if args.binary else '3-class'
    print(f'모드: {mode}')
    print(f'출력: {args.output}\n')

    # 우리 어노테이션
    print('[1/2] 우리 어노테이션 처리 중...')
    our_train, our_val = process_our_data(
        Path(args.images), Path(args.ann),
        out_train, out_val,
        args.val_ratio, args.binary, args.half_width,
    )
    print(f'  완료: train {our_train}장  val {our_val}장')

    # BFMC 데이터
    print('\n[2/2] BFMC 데이터 처리 중...')
    bfmc_train, bfmc_val = process_bfmc_data(
        Path(args.bfmc), out_train, out_val, args.binary,
    )
    print(f'  완료: train {bfmc_train}장  val {bfmc_val}장')

    total_train = our_train + bfmc_train
    total_val   = our_val   + bfmc_val
    nc = 2 if args.binary else 3
    cw = '1.0 12.0' if args.binary else '1.0 12.0 12.0'

    print(f'\n{"="*50}')
    print(f'  전체 train: {total_train}장  val: {total_val}장')
    print(f'  저장 위치: {args.output}')
    print(f'\n학습 명령어:')
    print(f'  python3 finetune.py \\')
    print(f'      --train_dir {args.output}/train \\')
    print(f'      --val_dir   {args.output}/val \\')
    print(f'      --n_classes {nc} --class_weights {cw}')


if __name__ == '__main__':
    main()
