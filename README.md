# 차선 어노테이션 툴

BiSeNet 학습을 위한 차선/정지선 어노테이션, 마스크 생성, 파인튜닝 도구입니다.

---

## 폴더 구조

```
BiseNet_Annotation/
├── annotate_lanes_web.py   # 어노테이션 툴
├── json_to_mask.py         # 마스크 변환 툴
├── finetune.py             # 학습 툴
├── model/
│   └── bisenetv2.py
├── images/                 ← 받은 이미지 여기에 넣기
├── annotations/            ← 어노테이션 결과 저장됨 (이 폴더를 제출)
├── output/                 ← 마스크 생성됨 (자동 생성)
└── finetune_output/        ← 학습 결과 저장됨 (자동 생성)
```

---

## 설치

```bash
pip install flask flask-socketio opencv-python torch torchvision tqdm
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

## STEP 2: 마스크 생성

어노테이션이 끝나면 마스크로 변환합니다.

```bash
# 3-class 버전 (0=배경, 1=차선, 2=정지선)
python3 json_to_mask.py --output ./output_3class

# 2-class 버전 (0=배경, 1=차선+정지선 통합)
python3 json_to_mask.py --output ./output_2class --binary
```

`output/train/`, `output/val/` 폴더가 자동 생성됩니다.

---

## STEP 3: 학습

`bisenet-0204.pth` 파일을 이 폴더에 복사한 뒤 실행합니다.

```bash
# 2-class 학습 (차선+정지선 통합)
python3 finetune.py \
    --train_dir ./output_2class/train \
    --val_dir   ./output_2class/val \
    --n_classes 2 \
    --epochs    40 \
    --lr        3e-4

# 3-class 학습 (차선/정지선 분리)
python3 finetune.py \
    --train_dir ./output_3class/train \
    --val_dir   ./output_3class/val \
    --n_classes 3 \
    --epochs    40 \
    --lr        3e-4
```

학습 결과:
- `finetune_output/checkpoints/best.pth` — val mIoU 기준 최고 모델
- `finetune_output/finetuned.pth` — 최종 모델

---

## 제출

어노테이션이 완료된 `annotations/` 폴더를 제출하세요.  
`output/`, `finetune_output/` 폴더는 제출하지 않아도 됩니다.
