# 차선 어노테이션 툴

BiSeNet 학습을 위한 차선/정지선 어노테이션, 마스크 생성, 파인튜닝 도구입니다.

---

## 폴더 구조

```
BiseNet_Annotation/
├── annotate_lanes_web.py   # STEP 1: 어노테이션 툴
├── prepare_dataset.py      # STEP 2: 전체 데이터셋 준비 (권장 - 우리 데이터 + BFMC 통합)
├── json_to_mask.py         # STEP 2a: 마스크 변환 툴 (우리 어노테이션만)
├── coco_to_mask.py         # STEP 2b: Roboflow COCO → 마스크 변환 (BFMC만)
├── finetune.py             # STEP 3a: 파인튜닝 (사전학습 가중치 사용)
├── train.py                # STEP 3b: scratch 학습 (우리 데이터만 사용)
├── diagnose.py             # STEP 4: 학습 후 평가 툴
├── inference.py            # STEP 5: 추론 툴
├── model/
│   └── bisenetv2.py
├── images/                 ← 받은 이미지 여기에 넣기
├── annotations/            ← 어노테이션 결과 저장됨 (이 폴더를 제출)
├── train_bfmc/             ← Roboflow 데이터셋 (train/, valid/ 포함)
├── dataset/                ← 통합 데이터셋 (자동 생성)
├── finetune_output/        ← 학습 결과 저장됨 (자동 생성)
└── diagnostics/            ← 평가 결과 저장됨 (자동 생성)
```

---

## 설치

```bash
pip install flask flask-socketio opencv-python torch torchvision tqdm matplotlib
```

---

## STEP 1: 어노테이션

```bash
python3 annotate_lanes_web.py
```

브라우저에서 `http://localhost:5001` 열기

특정 프레임부터 시작하려면:

```bash
python3 annotate_lanes_web.py --start 400
```

### 조작법

| 키 / 동작 | 설명 |
|---|---|
| 이미지 위 클릭 | 점 찍기 |
| `Space` | 현재 선 완성 후 다음 선 시작 |
| `Enter` / `→` | 다음 이미지로 넘어가기 |
| `←` | 이전 이미지로 돌아가기 |
| `U` | 마지막 점 취소 |
| `R` | 현재 이미지 초기화 |
| `S` | 이미지 스킵 |
| `1` | 차선 모드 (초록색) |
| `2` | 정지선 모드 (빨간색) |
| Jump to Frame 입력창 | 특정 프레임으로 바로 이동 |

### 클래스 구분

| 클래스 | 대상 | 색상 |
|---|---|---|
| 1 - 차선 | 내 차로의 왼쪽/오른쪽 경계선 | 초록 |
| 2 - 정지선 | 정지선, 횡단보도 | 빨강 |

### 어노테이션 규칙

- 내가 달리는 차로의 **왼쪽 + 오른쪽 차선만** 찍기
- 역방향 차선, 옆 차로 차선은 찍지 않기
- 차선 하나당 **8~12점** 정도 (이미지 하단 → 소실점 방향)
- 차선이 흐릿해지는 지점에서 멈춰도 됨
- 정지선은 `2`키로 전환 후 찍기

---

## STEP 2: 데이터셋 준비

### STEP 2 (권장): 통합 데이터셋 한 번에 생성

우리 어노테이션 + BFMC 데이터를 `dataset/` 하나로 합칩니다.

```bash
# 3-class (배경 / 차선 / 정지선)
python3 prepare_dataset.py

# 2-class (배경 / 차선+정지선 통합)
python3 prepare_dataset.py --binary
```

출력:
```
dataset/
├── train/
│   ├── images/   ← 우리 train + BFMC train
│   └── masks/
└── val/
    ├── images/   ← 우리 val + BFMC val
    └── masks/
```

---

### STEP 2a (개별): 직접 어노테이션한 데이터만

```bash
# 2-class
python3 json_to_mask.py --output ./output_2class --binary

# 3-class
python3 json_to_mask.py --output ./output_3class
```

### STEP 2b (개별): Roboflow(COCO) 데이터 변환

`train_bfmc/` 폴더에 Roboflow에서 내려받은 COCO 데이터를 넣은 뒤 실행합니다.

**카테고리 매핑** (나머지 `lane`, `dash_line`은 무시):
- `line` → class 1 (차선)
- `intersection` → class 2 (정지선)

**파일/폴더 명명 규칙** (기존 데이터와 구분):
- 파일: `frame_2115_bfmc_0.jpg` (원본명 + `_bfmc` + aug 인덱스)
- 폴더: `train_bfmc/`, `val_bfmc/`

```bash
# 3-class 변환 (권장)
python3 coco_to_mask.py

# 2-class 변환
python3 coco_to_mask.py --binary
```

출력 구조:
```
output_bfmc/
├── train_bfmc/
│   ├── images/  ← frame_XXXX_bfmc_N.jpg
│   └── masks/   ← frame_XXXX_bfmc_N.png
└── val_bfmc/
    ├── images/
    └── masks/
```

입력 데이터(`train_bfmc/`) 구조:
```
train_bfmc/
├── train/
│   ├── _annotations.coco.json
│   └── *.jpg
└── valid/
    ├── _annotations.coco.json
    └── *.jpg
```

| 모드 | 클래스 | 용도 |
|---|---|---|
| `--binary` | 2-class (배경 / 차선+정지선) | 단순 차선 검출 |
| 기본 | 3-class (배경 / 차선 / 정지선) | 차선·정지선 개별 검출 |

---

## STEP 3: 학습

두 가지 방식 중 선택합니다.

### STEP 3a: 파인튜닝 (사전학습 가중치 사용, 권장)

`bisenet-0204.pth` 파일을 이 폴더에 복사한 뒤 실행합니다.

```bash
# 2-class 파인튜닝 (배경 / 차선+정지선)
python3 finetune.py \
    --train_dir    ./output_2class/train \
    --val_dir      ./output_2class/val \
    --n_classes    2 \
    --epochs       120 \
    --lr           5e-3

# 3-class 파인튜닝 (배경 / 차선 / 정지선)
python3 finetune.py \
    --train_dir    ./output_3class/train \
    --val_dir      ./output_3class/val \
    --n_classes    3 \
    --epochs       120 \
    --lr           5e-3 \
    --class_weights 1.0 12.0 12.0
```

> **3-class 파인튜닝 참고**: 사전학습 모델(bisenet-0204.pth)은 2-class 출력 헤드를 가집니다.
> n_classes=3으로 실행하면 헤드 가중치만 랜덤 초기화되고 backbone은 그대로 이어받습니다.
> scratch보다 수렴이 빠릅니다.

### STEP 3b: Scratch 학습 (우리 데이터만 사용)

사전학습 가중치 없이 처음부터 학습합니다. 수렴까지 epoch이 더 필요합니다.

```bash
# 2-class scratch
python3 train.py \
    --train_dir ./output_2class/train \
    --val_dir   ./output_2class/val \
    --epochs    300

# 3-class scratch (배경 / 차선 / 정지선)
python3 train.py \
    --train_dir    ./output_3class/train \
    --val_dir      ./output_3class/val \
    --n_classes    3 \
    --epochs       300 \
    --class_weights 1.0 12.0 12.0
```

| | finetune.py | train.py |
|---|---|---|
| 초기 가중치 | bisenet-0204.pth (backbone만) | 랜덤 초기화 |
| 권장 epochs | 120 | 300 |
| 결과 파일 | best.pth | best.pth |
| 출력 폴더 | finetune_output/ | train_output/ |

---

### 학습 주요 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `--image_size` | `512 1024` | 입력 이미지 크기 (H W) |
| `--lr` | `5e-3` | 학습률 (backbone `lr`, head `lr*10` 자동 적용) |
| `--weight_decay` | `5e-4` | Conv weight 정규화 (BN/bias는 0 자동 적용) |
| `--batch_size` | `8` | 배치 크기 |
| `--epochs` | `120` | 학습 epoch 수 |
| `--class_weights` | `1.0 12.0` | 클래스 가중치 (배경 / 차선) |
| `--resume` | `None` | 이어서 학습할 체크포인트 경로 (`epoch_010.pth` 등) |

### 학습 결과 파일

```
finetune_output/
├── checkpoints/
│   ├── best.pth          ← val mIoU 기준 최고 모델 (이걸 사용)
│   └── epoch_010.pth     ← 주기적 체크포인트
└── best.onnx             ← ONNX 변환 결과
```

---

## STEP 4: 평가

학습된 모델의 정확도를 정밀하게 측정합니다.

```bash
# 2-class 평가
python3 diagnose.py \
    --checkpoint ./finetune_output/checkpoints/best.pth \
    --data_dir   ./output_2class/val \
    --output_dir ./diagnostics

# 3-class 평가
python3 diagnose.py \
    --checkpoint ./finetune_output/checkpoints/best.pth \
    --data_dir   ./output_3class/val \
    --n_classes  3 \
    --output_dir ./diagnostics_3class
```

### 출력 결과

| 파일 | 내용 |
|---|---|
| `metrics.json` | mIoU, Accuracy, 클래스별 IoU/Precision/Recall |
| `confusion_matrix.png` | 혼동 행렬 시각화 |
| `visualizations/` | 원본 / GT / 예측 3단 비교 이미지 (기본 20장) |

### 주요 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `--image_size` | `512 1024` | 학습 때와 동일하게 맞출 것 |
| `--num_viz` | `20` | 시각화 샘플 수 |

---

## STEP 5: 추론

학습된 모델로 새 이미지/동영상에 차선을 검출합니다.

```bash
# 이미지 한 장
python3 inference.py \
    --checkpoint ./finetune_output/checkpoints/best.pth \
    --input  ./test.jpg \
    --output ./result.png

# 디렉토리 전체 (자동 감지)
python3 inference.py \
    --checkpoint ./finetune_output/checkpoints/best.pth \
    --input  ./test_images/ \
    --output ./results/

# 동영상
python3 inference.py \
    --checkpoint ./finetune_output/checkpoints/best.pth \
    --input  ./video.mp4 \
    --output ./output.mp4
```

### 주요 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---|---|
| `--image_size` | `512 1024` | 학습 때와 동일하게 맞출 것 |
| `--alpha` | `0.5` | 오버레이 투명도 (0=원본, 1=마스크만) |
| `--device` | `cuda` | `cuda` 또는 `cpu` |

---

python3 finetune.py --base_model ./finetune_output/checkpoints/best.pth --train_dir ./dataset/train --val_dir ./dataset/val --n_classes 3 --class_weights 1.0 12.0 12.0 --epochs 120 --lr 5e-3


---

For 영교
python3 annotate_lanes_web.py --images ./dataset_newLab/images --ann ./dataset_newLab/annotations --port   5001 
500~727