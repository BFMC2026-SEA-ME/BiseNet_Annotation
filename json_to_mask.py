#!/usr/bin/env python3
"""
STEP 3: JSON 어노테이션 → 바이너리 마스크 PNG 변환

annotate_lanes_web.py 로 생성된 JSON을 BiSeNet 학습용 마스크로 변환한다.
  0 = background
  1 = lane

사용법:
  python3 json_to_mask.py \
      --images  ./dataset/raw_images \
      --ann     ./dataset/annotations \
      --output  ./dataset/train
"""

import argparse
import json
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


LANE_THICKNESS = 12  # 픽셀 단위 차선 두께 (해상도에 맞게 조정)


def json_to_mask(img_path: Path, ann_path: Path, out_img_dir: Path, out_mask_dir: Path,
                 binary: bool = False):
    img = cv2.imread(str(img_path))
    if img is None:
        print(f'  SKIP (이미지 읽기 실패): {img_path.name}')
        return

    h, w = img.shape[:2]

    with open(ann_path, 'r') as f:
        ann = json.load(f)

    # 새 포맷: annotations (class 포함) / 구 포맷: lanes (class=1 처리)
    if 'annotations' in ann:
        items = ann['annotations']
    else:
        items = [{'class': 1, 'points': pts} for pts in ann.get('lanes', [])]

    mask = np.zeros((h, w), dtype=np.uint8)

    for item in items:
        cls      = item.get('class', 1)
        pts_list = item.get('points', [])
        if len(pts_list) < 2:
            continue
        # binary 모드: class 2(정지선) → 1로 통합
        if binary:
            cls = 1
        pts = np.array(pts_list, dtype=np.int32)
        cv2.polylines(mask, [pts], isClosed=False,
                      color=cls, thickness=LANE_THICKNESS)

    cv2.imwrite(str(out_img_dir  / f'{img_path.stem}.jpg'),  img)
    cv2.imwrite(str(out_mask_dir / f'{img_path.stem}.png'),  mask)


def split_train_val(samples: list, val_ratio: float = 0.15):
    import random
    random.shuffle(samples)
    val_n = max(1, int(len(samples) * val_ratio))
    return samples[val_n:], samples[:val_n]


def main():
    global LANE_THICKNESS
    parser = argparse.ArgumentParser()
    parser.add_argument('--images',    default='./images',
                        help='원본 이미지 디렉토리')
    parser.add_argument('--ann',       default='./annotations',
                        help='JSON 어노테이션 디렉토리')
    parser.add_argument('--output',    default='./output',
                        help='출력 루트 (train/ val/ 자동 생성)')
    parser.add_argument('--thickness', type=int, default=LANE_THICKNESS,
                        help=f'마스크 차선 두께 px (기본: {LANE_THICKNESS})')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                        help='검증 데이터 비율 (기본: 0.15)')
    parser.add_argument('--binary', action='store_true',
                        help='정지선(class 2)을 차선(class 1)으로 통합 → 0/1 이진 마스크')
    args = parser.parse_args()

    LANE_THICKNESS = args.thickness

    img_dir = Path(args.images)
    ann_dir = Path(args.ann)
    out_dir = Path(args.output)

    # 어노테이션이 있는 이미지만 수집
    samples = []
    for ann_path in sorted(ann_dir.glob('*.json')):
        img_path = img_dir / f'{ann_path.stem}.jpg'
        if not img_path.exists():
            img_path = img_dir / f'{ann_path.stem}.png'
        if img_path.exists():
            samples.append((img_path, ann_path))

    if not samples:
        print(f'ERROR: {ann_dir} 에서 어노테이션을 찾을 수 없습니다.')
        return

    print(f'총 {len(samples)}개 샘플 발견')

    train_samples, val_samples = split_train_val(samples, args.val_ratio)
    print(f'  train: {len(train_samples)}  val: {len(val_samples)}')

    for split, split_samples in [('train', train_samples), ('val', val_samples)]:
        img_out  = out_dir / split / 'images'
        mask_out = out_dir / split / 'masks'
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)

        print(f'\n[{split}] 마스크 생성 중...')
        for img_path, ann_path in tqdm(split_samples):
            json_to_mask(img_path, ann_path, img_out, mask_out, binary=args.binary)

    print(f'\n완료!')
    print(f'  {out_dir / "train"}  →  학습 데이터')
    print(f'  {out_dir / "val"}    →  검증 데이터')
    print(f'\n다음 단계:')
    print(f'  python3 finetune.py --train_dir {out_dir / "train"} --val_dir {out_dir / "val"}')


if __name__ == '__main__':
    main()
