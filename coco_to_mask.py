#!/usr/bin/env python3
"""
Roboflow COCO 형식 → BiSeNet 학습용 마스크 + 어노테이션 JSON 변환

카테고리 매핑 (우리 기준):
  line (4)          →  class 1 (차선)
  intersection (2)  →  class 2 (정지선)
  lane (0,3), dash_line (1)  →  무시

파일명 규칙:
  extra.name 기반 + _bfmc_N 인덱스
  예) frame_2115.jpg → frame_2115_bfmc_0.jpg / _1.jpg / _2.jpg

출력 구조:
  output_bfmc/
  ├── train_bfmc/
  │   ├── images/       ← 이미지
  │   ├── masks/        ← 마스크 PNG (학습용)
  │   └── annotations/  ← 어노테이션 JSON (우리 포맷, annotate_lanes_web 호환)
  └── val_bfmc/
      ├── images/
      ├── masks/
      └── annotations/

사용법:
  python3 coco_to_mask.py           # 3-class
  python3 coco_to_mask.py --binary  # 2-class
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# 사용할 카테고리만 (나머지 lane/dash_line 무시)
CAT_MAP = {
    4: 1,   # line         → class 1 차선
    2: 2,   # intersection → class 2 정지선
}


# ── 폴리곤 → 센터라인 변환 ─────────────────────────────────────────────────────
def polygon_to_centerline(flat_seg: list) -> list:
    """
    COCO flat 폴리곤 [x0,y0,x1,y1,...] → 센터라인 [[x,y], ...]

    COCO 차선 폴리곤은 한쪽 엣지를 따라 올라가고 반대편을 따라 내려오는
    형태이므로, 앞 절반·뒤 절반의 중점을 구하면 센터라인이 된다.
    """
    pts = [[int(flat_seg[i]), int(flat_seg[i + 1])]
           for i in range(0, len(flat_seg) - 1, 2)]
    n = len(pts)

    if n <= 2:
        return pts

    half   = n // 2
    side1  = pts[:half]
    side2  = list(reversed(pts[half:]))   # 반대편 엣지를 뒤집어 방향 일치

    # 짧은 쪽에 맞춤
    length = min(len(side1), len(side2))
    side1  = side1[:length]
    side2  = side2[:length]

    return [[(s1[0] + s2[0]) // 2, (s1[1] + s2[1]) // 2]
            for s1, s2 in zip(side1, side2)]


def polygon_to_outline(flat_seg: list) -> list:
    """intersection(정지선)처럼 면적형 폴리곤은 외곽선 그대로 반환."""
    return [[int(flat_seg[i]), int(flat_seg[i + 1])]
            for i in range(0, len(flat_seg) - 1, 2)]


# ── 마스크 생성 ────────────────────────────────────────────────────────────────
def seg_to_mask(h: int, w: int, annotations: list, binary: bool) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)

    for cls_draw in [1, 2]:   # class 1 먼저, class 2(정지선)가 덮음
        for ann in annotations:
            cls = CAT_MAP.get(ann['category_id'])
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

    return mask


# ── 어노테이션 JSON 생성 ───────────────────────────────────────────────────────
def build_annotation_json(stem: str, h: int, w: int,
                           annotations: list, binary: bool) -> dict:
    """우리 커스텀 JSON 포맷으로 변환."""
    ann_list = []
    for ann in annotations:
        cls = CAT_MAP.get(ann['category_id'])
        if cls is None:
            continue
        if binary:
            cls = 1

        for seg in ann.get('segmentation', []):
            if len(seg) < 6:
                continue

            cat_id = ann['category_id']
            if cat_id == 4:          # line → 센터라인 추출
                points = polygon_to_centerline(seg)
            else:                    # intersection → 외곽선 그대로
                points = polygon_to_outline(seg)

            if len(points) >= 2:
                ann_list.append({'class': cls, 'points': points})

    return {
        'image':       f'{stem}.jpg',
        'width':       w,
        'height':      h,
        'annotations': ann_list,
    }


# ── split 처리 ────────────────────────────────────────────────────────────────
def process_split(coco_json: Path, images_dir: Path,
                  out_img_dir: Path, out_mask_dir: Path, out_ann_dir: Path,
                  binary: bool) -> int:
    for d in (out_img_dir, out_mask_dir, out_ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    with open(coco_json, encoding='utf-8') as f:
        coco = json.load(f)

    id_to_img = {img['id']: img for img in coco['images']}

    img_anns: dict[int, list] = defaultdict(list)
    for ann in coco['annotations']:
        img_anns[ann['image_id']].append(ann)

    name_counter: dict[str, int] = defaultdict(int)
    count = 0

    for img_id, img_info in tqdm(id_to_img.items()):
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

        # 마스크
        mask = seg_to_mask(h, w, anns, binary)
        shutil.copy(src_img, out_img_dir / f'{stem}.jpg')
        cv2.imwrite(str(out_mask_dir / f'{stem}.png'), mask)

        # 어노테이션 JSON
        ann_json = build_annotation_json(stem, h, w, anns, binary)
        with open(out_ann_dir / f'{stem}.json', 'w', encoding='utf-8') as f:
            json.dump(ann_json, f, ensure_ascii=False, indent=2)

        count += 1

    return count


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',  default='./train_bfmc')
    parser.add_argument('--output', default='./output_bfmc')
    parser.add_argument('--binary', action='store_true',
                        help='정지선도 class 1로 통합 (2-class)')
    args = parser.parse_args()

    root = Path(args.input)
    out  = Path(args.output)
    mode = 'binary (2-class)' if args.binary else '3-class'
    print(f'변환 모드 : {mode}')
    print(f'카테고리  : line(4)→class1  intersection(2)→class2  나머지→무시')
    print(f'입력      : {root}  →  출력: {out}\n')

    for src_split, dst_split in [('train', 'train'), ('valid', 'val')]:
        coco_json  = root / src_split / '_annotations.coco.json'
        images_dir = root / src_split
        if not coco_json.exists():
            print(f'[{src_split}] JSON 없음, 스킵')
            continue

        split_out = out / f'{dst_split}_bfmc'
        print(f'[{src_split} → {dst_split}_bfmc]')
        n = process_split(
            coco_json, images_dir,
            split_out / 'images',
            split_out / 'masks',
            split_out / 'annotations',
            args.binary,
        )
        print(f'  {n}장 완료  (images/ masks/ annotations/)\n')

    nc = 2 if args.binary else 3
    cw = '1.0 12.0' if args.binary else '1.0 12.0 12.0'
    print(f'전체 완료: {out}')
    print(f'\n학습 명령어:')
    print(f'  python3 finetune.py \\')
    print(f'      --train_dir {out}/train_bfmc \\')
    print(f'      --val_dir   {out}/val_bfmc \\')
    print(f'      --n_classes {nc} --class_weights {cw}')


if __name__ == '__main__':
    main()
