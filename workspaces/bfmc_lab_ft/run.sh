#!/bin/bash
# BFMC → Lab 파인튜닝 → 진단
# bfmc_only/output/checkpoints/best.pth 를 시작점으로 BFMC+Lab 데이터 추가 학습
# 실행: bash workspaces/bfmc_lab_ft/run.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORKSPACE="$ROOT/workspaces/bfmc_lab_ft"

# ── 파라미터 ──────────────────────────────────────────────
EPOCHS=100
BATCH=8
LR=1e-3
N_CLASSES=3
CLASS_WEIGHTS="1.0 12.0 12.0"
IMAGE_SIZE="512 1024"
SAVE_INTERVAL=10
WARMUP_EPOCHS=5
EARLY_STOP=30
# ──────────────────────────────────────────────────────────

BASE_MODEL="$ROOT/workspaces/bfmc_only/output/checkpoints/best.pth"
BFMC_TRAIN="$ROOT/output_bfmc/train_bfmc_clean"
BFMC_VAL="$ROOT/output_bfmc/val_bfmc"
LAB_TRAIN="$ROOT/output_3class/train"
LAB_VAL="$ROOT/output_3class/val"
OUTPUT="$WORKSPACE/output"
DIAG="$WORKSPACE/diagnostics"

echo "======================================================"
echo " BFMC → Lab  |  finetune  |  3-class"
echo " base model : $BASE_MODEL"
echo " train: $(ls $BFMC_TRAIN/images/*.jpg 2>/dev/null | wc -l)장(BFMC) + $(ls $LAB_TRAIN/images/*.jpg 2>/dev/null | wc -l)장(Lab)"
echo " val  : $(ls $BFMC_VAL/images/*.jpg 2>/dev/null | wc -l)장(BFMC) + $(ls $LAB_VAL/images/*.jpg 2>/dev/null | wc -l)장(Lab)"
echo "======================================================"

# ── Step 1: BFMC 마스크 재생성 ────────────────────────────
echo ""
echo "[1/3] BFMC 마스크 재생성..."
python3 - <<PYEOF
import cv2, json, numpy as np
from pathlib import Path

THICKNESS = 12
ROOT = "$ROOT"

for split_dir in [
    ROOT + '/output_bfmc/train_bfmc_clean',
    ROOT + '/output_bfmc/val_bfmc',
]:
    ann_dir  = Path(split_dir) / 'annotations'
    mask_dir = Path(split_dir) / 'masks'
    img_dir  = Path(split_dir) / 'images'
    mask_dir.mkdir(parents=True, exist_ok=True)

    updated = 0
    for ann_path in sorted(ann_dir.glob('*.json')):
        img_path = img_dir / (ann_path.stem + '.jpg')
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        with open(ann_path) as f:
            ann = json.load(f)
        mask = np.zeros((h, w), dtype=np.uint8)
        for item in ann.get('annotations', []):
            cls = item.get('class', 1)
            pts = item.get('points', [])
            if len(pts) < 2:
                continue
            cv2.polylines(mask, [np.array(pts, dtype=np.int32)],
                          isClosed=False, color=cls, thickness=THICKNESS)
        cv2.imwrite(str(mask_dir / (ann_path.stem + '.png')), mask)
        updated += 1
    print(f'  {split_dir}: {updated}개 마스크 생성')
PYEOF

# ── Step 2: 파인튜닝 ──────────────────────────────────────
echo ""
echo "[2/3] 파인튜닝 시작..."
python3 "$ROOT/finetune.py" \
    --base_model          "$BASE_MODEL"              \
    --train_dir           "$BFMC_TRAIN" "$LAB_TRAIN" \
    --val_dir             "$BFMC_VAL"   "$LAB_VAL"   \
    --output              "$OUTPUT"                  \
    --n_classes           $N_CLASSES                 \
    --class_weights       $CLASS_WEIGHTS             \
    --epochs              $EPOCHS                    \
    --batch_size          $BATCH                     \
    --lr                  $LR                        \
    --image_size          $IMAGE_SIZE                \
    --save_interval       $SAVE_INTERVAL             \
    --warmup_epochs       $WARMUP_EPOCHS             \
    --early_stop_patience $EARLY_STOP

# ── Step 3: 진단 ──────────────────────────────────────────
echo ""
echo "[3/3] 진단 중..."
python3 "$ROOT/diagnose.py" \
    --checkpoint    "$OUTPUT/checkpoints/best.pth" \
    --data_dir      "$LAB_VAL"                     \
    --output_dir    "$DIAG"                        \
    --n_classes     $N_CLASSES                     \
    --extra_viz_dir "$BFMC_VAL"

echo ""
echo "======================================================"
echo " 완료!"
echo " 체크포인트 : $OUTPUT/checkpoints/best.pth"
echo " ONNX       : $OUTPUT/best.onnx"
echo " 진단 결과  : $DIAG/"
echo "======================================================"
