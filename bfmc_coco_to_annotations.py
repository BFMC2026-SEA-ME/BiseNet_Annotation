#!/usr/bin/env python3
"""
BFMC COCO JSON → 이미지별 어노테이션 JSON 변환

train_bfmc/{train,valid}/_annotations.coco.json 을 읽어
lab 어노테이션(annotations/*.json)과 동일한 형식으로 이미지별 JSON을 생성합니다.

출력 형식:
  {
    "image": "frame_2115_bfmc_0.jpg",
    "width": 720,
    "height": 480,
    "annotations": [
      {"class": 1, "points": [[x1,y1], [x2,y2], ...]},
      {"class": 2, "points": [[x1,y1], ...]}
    ]
  }

카테고리 매핑 (prepare_dataset.py 와 동일):
  4 (line)         → class 1
  2 (intersection) → class 2
  나머지           → 무시

사용법:
  python3 bfmc_coco_to_annotations.py
  python3 bfmc_coco_to_annotations.py --bfmc ./train_bfmc --output ./annotations_bfmc
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


# prepare_dataset.py 와 동일한 매핑
BFMC_CAT_MAP = {4: 1, 2: 2}


def coco_to_annotations(coco_json: Path, output_dir: Path):
    with open(coco_json, encoding='utf-8') as f:
        coco = json.load(f)

    id_to_img = {img['id']: img for img in coco['images']}

    img_anns: dict = defaultdict(list)
    for ann in coco['annotations']:
        img_anns[ann['image_id']].append(ann)

    name_counter: dict = defaultdict(int)
    saved = 0

    for img_id, img_info in id_to_img.items():
        raw_name = img_info.get('extra', {}).get('name', img_info['file_name'])
        base = Path(raw_name).stem
        idx  = name_counter[base]
        name_counter[base] += 1
        stem = f'{base}_bfmc_{idx}'

        annotations = []
        for ann in img_anns.get(img_id, []):
            cls = BFMC_CAT_MAP.get(ann['category_id'])
            if cls is None:
                continue
            for seg in ann.get('segmentation', []):
                if len(seg) < 4:
                    continue
                coords = list(seg)
                points = [[int(coords[i]), int(coords[i+1])]
                          for i in range(0, len(coords) - 1, 2)]
                if len(points) >= 2:
                    annotations.append({'class': cls, 'points': points})

        result = {
            'image':       f'{stem}.jpg',
            'width':       img_info['width'],
            'height':      img_info['height'],
            'annotations': annotations,
        }

        out_path = output_dir / f'{stem}.json'
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        saved += 1

    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bfmc',   default='./train_bfmc',
                        help='BFMC Roboflow 데이터 루트 (train/ valid/ 포함)')
    parser.add_argument('--output', default='./annotations_bfmc',
                        help='출력 디렉토리')
    args = parser.parse_args()

    bfmc_root  = Path(args.bfmc)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for split in ['train', 'valid']:
        coco_json = bfmc_root / split / '_annotations.coco.json'
        if not coco_json.exists():
            print(f'  [{split}] JSON 없음, 스킵: {coco_json}')
            continue
        n = coco_to_annotations(coco_json, output_dir)
        print(f'  [{split}] {n}개 JSON 생성')
        total += n

    print(f'\n완료: {output_dir}/ 에 총 {total}개 JSON 저장')


if __name__ == '__main__':
    main()
