# 차선 어노테이션 툴

BiSeNet 파인튜닝을 위한 차선 어노테이션 및 마스크 생성 도구입니다.

---

## 폴더 구조

```
BiseNet_Annotation/
├── annotate_lanes_web.py   # 어노테이션 툴
├── json_to_mask.py         # 마스크 변환 툴
├── images/                 ← 받은 이미지 여기에 넣기
└── annotations/            ← 어노테이션 결과 저장됨 (이 폴더를 제출)
```

---

## 설치

```bash
pip install flask flask-socketio opencv-python
```

---

## STEP 1: 어노테이션

```bash
python3 annotate_lanes_web.py
```

브라우저에서 `http://localhost:5001` 열기

### 조작법

| 키 / 동작 | 설명 |
|---|---|
| 이미지 위 클릭 | 차선 위에 점 찍기 |
| `Space` | 현재 차선 완성 후 다음 차선 시작 |
| `Enter` | 다음 이미지로 넘어가기 |
| `Z` | 마지막 점 취소 |
| `C` | 현재 차선 초기화 |
| `←` | 이전 이미지로 돌아가기 |

### 어노테이션 규칙

- **내가 달리는 차로의 왼쪽 차선 + 오른쪽 차선만** 찍기
- 역방향 차선, 옆 차로 차선은 찍지 않기
- 차선 하나당 **8~12점** 정도 (이미지 하단 → 소실점 방향)
- 차선이 흐릿해지는 지점에서 멈춰도 됨

---

## STEP 2: 마스크 생성

어노테이션이 끝나면 마스크로 변환합니다.

```bash
python3 json_to_mask.py
```

`output/train/`, `output/val/` 폴더가 자동 생성됩니다.

---

## 제출

어노테이션이 완료된 `annotations/` 폴더를 제출하세요.  
(마스크가 저장된 `output/` 폴더는 제출하지 않아도 됩니다.)
