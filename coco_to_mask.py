#!/usr/bin/env python3
"""
Roboflow COCO 형식 → BiSeNet 학습용 마스크 변환

train_bfmc/train/, train_bfmc/valid/ 의 COCO 어노테이션을
output_3class(또는 output_2class)에 추가한다.

카테고리 매핑:
  lane(0), dash_line(1), lane(3), line(4)  →  class 1 (차선)
  intersection(2)                           →  class 2 (정지선)

파일명: bfmc_XXXXX.jpg / bfmc_XXXXX.png  (기존 frame_XXXXX와 충돌 없음)

사용법:
  # 3-class (차선 / 정지선 구분)
  python3 coco_to_mask.py --output ./output_3class

  # 2-class (통합)
  python3 coco_to_mask.py --output ./output_2class --binary
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# COCO category_id → 우리 class
CAT_MAP = {
    0: 1,   # lane
    1: 1,   # dash_line
    2: 2,   # intersection → 정지선
    3: 1,   # lane
    4: 1,   # line
}


def seg_to_mask(h, w, annotations, binary):
    mask = np.zeros((h, w), dtype=np.uint8)

    # class 1 먼저 그리고 class 2(정지선)를 덮어씌움
    anns_sorted = sorted(annotations, key=lambda a: CAT_MAP.get(a['category_id'], 1))

    for ann in anns_sorted:
        cls = 1 if binary else CAT_MAP.get(ann['category_id'], 1)
        for seg in ann.get('segmentation', []):
            if len(seg) < 6:
                continue
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask, [pts], color=cls)

    return mask


def process_split(coco_json, images_dir, out_img_dir, out_mask_dir, binary, offset):
    """한 split 처리. offset: 파일 번호 시작값. 처리한 개수 반환."""
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_json, encoding='utf-8') as f:
        coco = json.load(f)

    id_to_img = {img['id']: img for img in coco['images']}
    img_anns: dict[int, list] = {}
    for ann in coco['annotations']:
        img_anns.setdefault(ann['image_id'], []).append(ann)

    count = 0
    for img_id, img_info in tqdm(id_to_img.items()):
        src_img = images_dir / img_info['file_name']
        if not src_img.exists():
            continue

        anns = img_anns.get(img_id, [])
        h, w = img_info['height'], img_info['width']
        mask = seg_to_mask(h, w, anns, binary)

        idx  = offset + count
        stem = f'bfmc_{idx:05d}'
        shutil.copy(src_img, out_img_dir  / f'{stem}.jpg')
        cv2.imwrite(str(out_mask_dir / f'{stem}.png'), mask)
        count += 1

    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',   default='./train_bfmc',
                        help='Roboflow 데이터셋 루트 (train/, valid/ 포함)')
    parser.add_argument('--output',  default='./output_3class',
                        help='출력 루트 (train/ val/ 에 추가)')
    parser.add_argument('--binary',  action='store_true',
                        help='모든 차선을 class 1로 통합 (2-class)')
    args = parser.parse_args()

    root   = Path(args.input)
    out    = Path(args.output)
    mode   = 'binary (2-class)' if args.binary else '3-class'
    print(f'변환 모드: {mode}')
    print(f'입력: {root}  →  출력: {out}\n')

    # 기존에 이미 bfmc_ 파일이 있으면 번호 이어서 시작
    existing = list((out / 'train' / 'images').glob('bfmc_*.jpg')) if (out / 'train' / 'images').exists() else []
    offset = max((int(p.stem.split('_')[1]) for p in existing), default=-1) + 1

    for split, out_split in [('train', 'train'), ('valid', 'val')]:
        coco_json  = root / split / '_annotations.coco.json'
        images_dir = root / split
        if not coco_json.exists():
            print(f'[{split}] COCO JSON 없음, 스킵')
            continue

        print(f'[{out_split}] 처리 중...')
        n = process_split(
            coco_json, images_dir,
            out / out_split / 'images',
            out / out_split / 'masks',
            args.binary, offset,
        )
        print(f'  {n}장 완료  (bfmc_{offset:05d} ~ bfmc_{offset+n-1:05d})')
        offset += n

    print(f'\n전체 완료: {out}')


if __name__ == '__main__':
    main()
