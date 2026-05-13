#!/bin/bash
# 이전 랩실(polygon fill) + 새 랩실 + BFMC v1 + BFMC v2 전체 파인튜닝
# v2 대비 변경: 이전 랩실 마스크를 output_3class_v2(polygon fill)로 교체
# 실행: bash workspaces/all_data_v3_ft/run.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORKSPACE="$ROOT/workspaces/all_data_v3_ft"

# ── 파라미터 ──────────────────────────────────────────────
EPOCHS=120
BATCH=8
LR=5e-5                 # best_0508 기반 파인튜닝 — head까지 로드되므로 더 낮은 LR
N_CLASSES=3
CLASS_WEIGHTS="1.0 6.0 6.0"
IMAGE_SIZE="512 1024"
SAVE_INTERVAL=10
WARMUP_EPOCHS=8         # 5 → 8: 안정적인 warm-up
EARLY_STOP=30
NEWLAB_HALF_WIDTH=8     # centerline 확장 반폭 (px) — 유효 차선 폭 = 2×이 값 ≈ 15px
NEWLAB_VAL_RATIO=0.1
# ──────────────────────────────────────────────────────────

BASE_MODEL="$ROOT/best_0508.pth"   # 3-class, mIoU 0.841 — bisenet-0204는 2-class라 head 재초기화됨

# 이전 랩실 (polygon fill 마스크 — output_3class_v2)
OLD_LAB_TRAIN="$ROOT/output_3class_v2/train"
OLD_LAB_VAL="$ROOT/output_3class_v2/val"

# BFMC v1
BFMC_TRAIN="$ROOT/output_bfmc/train_bfmc_clean"
BFMC_VAL="$ROOT/output_bfmc/val_bfmc"

# BFMC v2 (이미지가 split 폴더 바로 아래에 위치)
BFMC_V2_SRC="$ROOT/dataset_bfmc_v2"
BFMC_V2_TRAIN="$WORKSPACE/bfmc_v2_processed/train"
BFMC_V2_VAL="$WORKSPACE/bfmc_v2_processed/valid"

# 새 랩실
NEWLAB_SRC="$ROOT/dataset_newLab"
NEWLAB_PROCESSED="$WORKSPACE/newlab_processed"
NEWLAB_TRAIN="$NEWLAB_PROCESSED/train"
NEWLAB_VAL="$NEWLAB_PROCESSED/val"

OUTPUT="$WORKSPACE/output"
DIAG="$WORKSPACE/diagnostics"

echo "======================================================"
echo " All-Data v3  |  finetune  |  3-class  (polygon fill masks)"
echo " base model  : $BASE_MODEL"
echo " 이전 랩실   : $OLD_LAB_TRAIN"
echo " 새 랩실     : $NEWLAB_SRC"
echo " BFMC v1     : $BFMC_TRAIN"
echo " BFMC v2     : $BFMC_V2_SRC  →  $BFMC_V2_TRAIN"
echo "======================================================"

# ── Step 1: 새 랩실 마스크 생성 + train/val 분할 ─────────
echo ""
echo "[1/6] 새 랩실 annotations → masks + train/val 분할..."
python3 - <<PYEOF
import cv2, json, shutil, numpy as np, random
from pathlib import Path

HALF_WIDTH = $NEWLAB_HALF_WIDTH
VAL_RATIO  = $NEWLAB_VAL_RATIO
SEED       = 42

src_ann  = Path("$NEWLAB_SRC/annotations")
src_img  = Path("$NEWLAB_SRC/images")
out_base = Path("$NEWLAB_PROCESSED")

def fill_centerline(mask, pts, cls, half_width):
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
    cv2.fillPoly(mask, [polygon], color=int(cls))

random.seed(SEED)
ann_files = sorted(src_ann.glob("*.json"))
random.shuffle(ann_files)

n_val   = max(1, int(len(ann_files) * VAL_RATIO))
val_set = set(a.stem for a in ann_files[:n_val])

stats = {"train": 0, "val": 0, "skip": 0}

for ann_path in ann_files:
    img_path = src_img / (ann_path.stem + ".jpg")
    if not img_path.exists():
        stats["skip"] += 1
        continue

    img = cv2.imread(str(img_path))
    if img is None:
        stats["skip"] += 1
        continue
    h, w = img.shape[:2]

    with open(ann_path) as f:
        ann = json.load(f)

    mask = np.zeros((h, w), dtype=np.uint8)
    for item in ann.get("annotations", []):
        cls = item.get("class", 1)
        pts = item.get("points", [])
        if len(pts) < 2:
            continue
        fill_centerline(mask, pts, cls, HALF_WIDTH)

    split = "val" if ann_path.stem in val_set else "train"
    img_out  = out_base / split / "images"
    mask_out = out_base / split / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    shutil.copy(img_path, img_out / img_path.name)
    cv2.imwrite(str(mask_out / (ann_path.stem + ".png")), mask)
    stats[split] += 1

print(f"  새 랩실  train: {stats['train']}장  val: {stats['val']}장  skip: {stats['skip']}장")
PYEOF

# ── Step 2: BFMC v1 마스크 재생성 ─────────────────────────
echo ""
echo "[2/6] BFMC v1 annotations → masks 재생성..."
python3 - <<PYEOF
import cv2, json, numpy as np
from pathlib import Path

# BFMC v1 annotations은 이미 closed polygon (first == last)이므로 fillPoly로 채운다.
for split_dir in ["$BFMC_TRAIN", "$BFMC_VAL"]:
    ann_dir  = Path(split_dir) / "annotations"
    mask_dir = Path(split_dir) / "masks"
    img_dir  = Path(split_dir) / "images"
    mask_dir.mkdir(parents=True, exist_ok=True)

    updated = 0
    for ann_path in sorted(ann_dir.glob("*.json")):
        img_path = img_dir / (ann_path.stem + ".jpg")
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        with open(ann_path) as f:
            ann = json.load(f)
        mask = np.zeros((h, w), dtype=np.uint8)
        for item in ann.get("annotations", []):
            cls = item.get("class", 1)
            pts = item.get("points", [])
            if len(pts) < 3:
                continue
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], color=int(cls))
        cv2.imwrite(str(mask_dir / (ann_path.stem + ".png")), mask)
        updated += 1
    print(f"  {Path(split_dir).name}: {updated}개 마스크 생성")
PYEOF

# ── Step 3: BFMC v2 images/ 심볼릭 링크 생성 ─────────────
# finetune.py는 split/images/*.jpg 구조를 기대하지만
# dataset_bfmc_v2는 이미지가 split/ 바로 아래에 있음
echo ""
echo "[3/6] BFMC v2 images/ symlink 구성..."
python3 - <<PYEOF
import os
from pathlib import Path

src_root = Path("$BFMC_V2_SRC")
out_root = Path("$WORKSPACE/bfmc_v2_processed")

for split, src_split_name in [("train", "train"), ("valid", "valid")]:
    src_split = src_root / src_split_name
    out_split = out_root / split
    img_out   = out_split / "images"
    mask_out  = out_split / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    mask_out.mkdir(parents=True, exist_ok=True)

    # images/ 아래에 원본 jpg 심볼릭 링크
    linked = 0
    for jpg in sorted(src_split.glob("*.jpg")):
        link = img_out / jpg.name
        if not link.exists():
            link.symlink_to(jpg.resolve())
        linked += 1

    # masks/ 아래에 원본 png 심볼릭 링크
    src_mask_dir = src_split / "masks"
    for png in sorted(src_mask_dir.glob("*.png")):
        link = mask_out / png.name
        if not link.exists():
            link.symlink_to(png.resolve())

    print(f"  BFMC v2 {split}: {linked}장 images 링크 완료")
PYEOF

# ── 데이터 수 출력 ────────────────────────────────────────
echo ""
echo "── 학습 데이터 현황 ──────────────────────────────────"
OL_TR=$(find "$OLD_LAB_TRAIN/images"  -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
NL_TR=$(find "$NEWLAB_TRAIN/images"   -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
BF_TR=$(find "$BFMC_TRAIN/images"    -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
B2_TR=$(find "$BFMC_V2_TRAIN/images" -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
OL_VL=$(find "$OLD_LAB_VAL/images"   -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
NL_VL=$(find "$NEWLAB_VAL/images"    -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
BF_VL=$(find "$BFMC_VAL/images"     -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
B2_VL=$(find "$BFMC_V2_VAL/images"  -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
echo "  train: ${OL_TR}(이전랩) + ${NL_TR}(새랩) + ${BF_TR}(BFMC v1) + ${B2_TR}(BFMC v2) = $((OL_TR+NL_TR+BF_TR+B2_TR))장"
echo "  val  : ${OL_VL}(이전랩) + ${NL_VL}(새랩) + ${BF_VL}(BFMC v1) + ${B2_VL}(BFMC v2) = $((OL_VL+NL_VL+BF_VL+B2_VL))장"
echo "──────────────────────────────────────────────────────"

# ── Step 4: 마스크 일관성 진단 ────────────────────────────
echo ""
echo "[4/6] 도메인 간 마스크 픽셀 비율 진단..."
python3 "$WORKSPACE/check_mask_consistency.py" \
    --mask_dirs "$OLD_LAB_TRAIN/masks" "$NEWLAB_TRAIN/masks" \
                "$BFMC_TRAIN/masks"   "$BFMC_V2_TRAIN/masks" \
    --names     "lab_train" "newlab_train" "bfmc_v1_train" "bfmc_v2_train" \
    --n_sample  50

# ── Step 5: 파인튜닝 ──────────────────────────────────────
echo ""
echo "[5/6] 파인튜닝 시작..."
python3 "$ROOT/finetune.py" \
    --base_model          "$BASE_MODEL"                                          \
    --train_dir           "$OLD_LAB_TRAIN" "$NEWLAB_TRAIN" "$BFMC_TRAIN" "$BFMC_V2_TRAIN" \
    --val_dir             "$OLD_LAB_VAL"   "$NEWLAB_VAL"   "$BFMC_VAL"   "$BFMC_V2_VAL"   \
    --output              "$OUTPUT"                                               \
    --n_classes           $N_CLASSES                                              \
    --class_weights       $CLASS_WEIGHTS                                          \
    --epochs              $EPOCHS                                                 \
    --batch_size          $BATCH                                                  \
    --lr                  $LR                                                     \
    --image_size          $IMAGE_SIZE                                             \
    --save_interval       $SAVE_INTERVAL                                          \
    --warmup_epochs       $WARMUP_EPOCHS                                          \
    --early_stop_patience $EARLY_STOP                                             \
    --head_lr_mult        1.0                                                     \
    --best_metric_mode    weighted                                                 \
    --bfmc_val_keywords   bfmc                                                    \
    --use_domain_sampler                                                          \
    --bfmc_train_weight   0.6

# ── Step 6: 진단 ──────────────────────────────────────────
echo ""
echo "[6/6] 진단 중..."
python3 "$ROOT/diagnose.py" \
    --checkpoint    "$OUTPUT/checkpoints/best.pth" \
    --data_dir      "$OLD_LAB_VAL"                 \
    --output_dir    "$DIAG/lab_val"                \
    --n_classes     $N_CLASSES                     \
    --extra_viz_dir "$BFMC_VAL"

python3 "$ROOT/diagnose.py" \
    --checkpoint    "$OUTPUT/checkpoints/best.pth" \
    --data_dir      "$NEWLAB_VAL"                  \
    --output_dir    "$DIAG/newlab_val"             \
    --n_classes     $N_CLASSES

python3 "$ROOT/diagnose.py" \
    --checkpoint    "$OUTPUT/checkpoints/best.pth" \
    --data_dir      "$BFMC_VAL"                    \
    --output_dir    "$DIAG/bfmc_v1_val"            \
    --n_classes     $N_CLASSES

python3 "$ROOT/diagnose.py" \
    --checkpoint    "$OUTPUT/checkpoints/best.pth" \
    --data_dir      "$BFMC_V2_VAL"                 \
    --output_dir    "$DIAG/bfmc_v2_val"            \
    --n_classes     $N_CLASSES

echo ""
echo "======================================================"
echo " 완료!"
echo " 체크포인트 : $OUTPUT/checkpoints/best.pth"
echo " 진단 결과  : $DIAG/{lab_val, newlab_val, bfmc_v1_val, bfmc_v2_val}/"
echo "======================================================"
