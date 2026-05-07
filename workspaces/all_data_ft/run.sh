#!/bin/bash
# 이전 랩실 + 새 랩실 + BFMC  전체 1700장 파인튜닝
# base: bisenet-0204.pth
# 실행: bash workspaces/all_data_ft/run.sh

set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORKSPACE="$ROOT/workspaces/all_data_ft"

# ── 파라미터 ──────────────────────────────────────────────
EPOCHS=120
BATCH=8
LR=5e-4
N_CLASSES=3
CLASS_WEIGHTS="1.0 12.0 12.0"
IMAGE_SIZE="512 1024"
SAVE_INTERVAL=10
WARMUP_EPOCHS=5
EARLY_STOP=30
NEWLAB_THICKNESS=10   # 새 랩실 이미지(640×480) 기준 차선 두께
BFMC_THICKNESS=12     # BFMC 차선 두께
NEWLAB_VAL_RATIO=0.1  # 새 랩실 val 비율
# ──────────────────────────────────────────────────────────

BASE_MODEL="$ROOT/bisenet-0204.pth"

# 이전 랩실
OLD_LAB_TRAIN="$ROOT/output_3class/train"
OLD_LAB_VAL="$ROOT/output_3class/val"

# BFMC
BFMC_TRAIN="$ROOT/output_bfmc/train_bfmc_clean"
BFMC_VAL="$ROOT/output_bfmc/val_bfmc"

# 새 랩실 (annotations → masks + split)
NEWLAB_SRC="$ROOT/dataset_newLab"
NEWLAB_PROCESSED="$WORKSPACE/newlab_processed"
NEWLAB_TRAIN="$NEWLAB_PROCESSED/train"
NEWLAB_VAL="$NEWLAB_PROCESSED/val"

OUTPUT="$WORKSPACE/output"
DIAG="$WORKSPACE/diagnostics"

echo "======================================================"
echo " All-Data  |  finetune  |  3-class"
echo " base model : $BASE_MODEL"
echo " 이전 랩실  : $OLD_LAB_TRAIN"
echo " 새 랩실    : $NEWLAB_SRC  →  $NEWLAB_PROCESSED"
echo " BFMC       : $BFMC_TRAIN"
echo "======================================================"

# ── Step 1: 새 랩실 마스크 생성 + train/val 분할 ─────────
echo ""
echo "[1/4] 새 랩실 annotations → masks + train/val 분할..."
python3 - <<PYEOF
import cv2, json, shutil, numpy as np, random
from pathlib import Path

THICKNESS     = $NEWLAB_THICKNESS
VAL_RATIO     = $NEWLAB_VAL_RATIO
SEED          = 42

src_ann  = Path("$NEWLAB_SRC/annotations")
src_img  = Path("$NEWLAB_SRC/images")
out_base = Path("$NEWLAB_PROCESSED")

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
        cv2.polylines(mask, [np.array(pts, dtype=np.int32)],
                      isClosed=False, color=int(cls), thickness=THICKNESS)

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

# ── Step 2: BFMC 마스크 재생성 ────────────────────────────
echo ""
echo "[2/4] BFMC annotations → masks 재생성..."
python3 - <<PYEOF
import cv2, json, numpy as np
from pathlib import Path

THICKNESS = $BFMC_THICKNESS

for split_dir in [
    "$BFMC_TRAIN",
    "$BFMC_VAL",
]:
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
            if len(pts) < 2:
                continue
            cv2.polylines(mask, [np.array(pts, dtype=np.int32)],
                          isClosed=False, color=int(cls), thickness=THICKNESS)
        cv2.imwrite(str(mask_dir / (ann_path.stem + ".png")), mask)
        updated += 1
    print(f"  {Path(split_dir).name}: {updated}개 마스크 생성")
PYEOF

# ── 데이터 수 출력 ────────────────────────────────────────
echo ""
echo "── 학습 데이터 현황 ──────────────────────────────────"
OL_TR=$(find "$OLD_LAB_TRAIN/images" -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
NL_TR=$(find "$NEWLAB_TRAIN/images"  -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
BF_TR=$(find "$BFMC_TRAIN/images"   -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
OL_VL=$(find "$OLD_LAB_VAL/images"  -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
NL_VL=$(find "$NEWLAB_VAL/images"   -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
BF_VL=$(find "$BFMC_VAL/images"     -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
echo "  train: ${OL_TR}(이전랩) + ${NL_TR}(새랩) + ${BF_TR}(BFMC) = $((OL_TR+NL_TR+BF_TR))장"
echo "  val  : ${OL_VL}(이전랩) + ${NL_VL}(새랩) + ${BF_VL}(BFMC) = $((OL_VL+NL_VL+BF_VL))장"
echo "──────────────────────────────────────────────────────"

# ── Step 3: 파인튜닝 ──────────────────────────────────────
echo ""
echo "[3/4] 파인튜닝 시작..."
python3 "$ROOT/finetune.py" \
    --base_model          "$BASE_MODEL"                         \
    --train_dir           "$OLD_LAB_TRAIN" "$NEWLAB_TRAIN" "$BFMC_TRAIN" \
    --val_dir             "$OLD_LAB_VAL"   "$NEWLAB_VAL"   "$BFMC_VAL"   \
    --output              "$OUTPUT"                             \
    --n_classes           $N_CLASSES                           \
    --class_weights       $CLASS_WEIGHTS                       \
    --epochs              $EPOCHS                              \
    --batch_size          $BATCH                               \
    --lr                  $LR                                  \
    --image_size          $IMAGE_SIZE                          \
    --save_interval       $SAVE_INTERVAL                       \
    --warmup_epochs       $WARMUP_EPOCHS                       \
    --early_stop_patience $EARLY_STOP

# ── Step 4: 진단 ──────────────────────────────────────────
echo ""
echo "[4/4] 진단 중..."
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
    --output_dir    "$DIAG/bfmc_val"               \
    --n_classes     $N_CLASSES

echo ""
echo "======================================================"
echo " 완료!"
echo " 체크포인트 : $OUTPUT/checkpoints/best.pth"
echo " 진단 결과  : $DIAG/{lab_val, newlab_val, bfmc_val}/"
echo "======================================================"
