#!/usr/bin/env python3
"""
BiSeNetV2 .pth → .onnx 변환 스크립트

사용법:
  # 기본 (logits 출력, 같은 디렉토리에 best.onnx 생성)
  python3 export_onnx.py --checkpoint ./workspaces/all_data_ft/output/checkpoints/best.pth

  # argmax 출력 (클래스 인덱스 직접 출력)
  python3 export_onnx.py --checkpoint ./best.pth --mode argmax

  # 출력 경로 및 클래스 수 지정
  python3 export_onnx.py --checkpoint ./best.pth --output ./best.onnx --n_classes 3 --image_size 512 1024
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2


class _LogitsModel(nn.Module):
    """eval 모드에서 logits 텐서만 반환 (튜플 아님)"""
    def __init__(self, model: BiSeNetV2):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits = self.model(x)[0]   # (logits,) 튜플에서 꺼냄
        return logits


class _ArgmaxModel(nn.Module):
    """eval 모드에서 클래스 인덱스(int64) 반환"""
    def __init__(self, model: BiSeNetV2):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits = self.model(x)[0]
        return logits.argmax(dim=1)  # [B, H, W]


def load_checkpoint(checkpoint: Path, n_classes: int, device: torch.device) -> BiSeNetV2:
    ckpt = torch.load(str(checkpoint), map_location=device, weights_only=False)

    # state_dict 추출 (다양한 저장 형식 대응)
    if isinstance(ckpt, dict):
        state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    else:
        state = ckpt

    # 키 앞에 'module.' 붙어있는 경우 제거 (DataParallel 저장본)
    if any(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}

    # n_classes를 체크포인트에서 자동 추론
    head_key = 'head.conv_out.1.weight'
    if head_key in state:
        detected = state[head_key].shape[0]
        if detected != n_classes:
            print(f'[경고] 체크포인트의 클래스 수({detected})와 --n_classes({n_classes})가 다릅니다.')
            print(f'       체크포인트 기준 {detected}으로 자동 설정합니다.')
            n_classes = detected

    # 모델 초기화: train 모드로 생성해야 aux 레이어 포함 로드 가능
    model = BiSeNetV2(n_classes=n_classes, aux_mode='train')
    missing, unexpected = model.load_state_dict(state, strict=False)

    if missing:
        print(f'[경고] 누락된 키 {len(missing)}개: {missing[:5]}{"..." if len(missing) > 5 else ""}')
    if unexpected:
        print(f'[경고] 예상치 못한 키 {len(unexpected)}개: {unexpected[:5]}{"..." if len(unexpected) > 5 else ""}')

    # eval 모드로 전환
    model.aux_mode = 'eval'
    model.eval()
    model.to(device)
    return model


def export(
    checkpoint: Path,
    output: Path,
    n_classes: int,
    image_size: tuple,
    mode: str,
    device: torch.device,
    opset: int,
):
    print(f'체크포인트 로드: {checkpoint}')
    base_model = load_checkpoint(checkpoint, n_classes, device)

    if mode == 'argmax':
        wrapper = _ArgmaxModel(base_model)
        output_names = ['pred']
        print('출력 모드: argmax  (shape: [B, H, W], dtype: int64)')
    else:
        wrapper = _LogitsModel(base_model)
        output_names = ['logits']
        print('출력 모드: logits  (shape: [B, n_classes, H, W], dtype: float32)')

    wrapper.eval()

    h, w = image_size
    dummy = torch.zeros(1, 3, h, w, device=device)

    print(f'입력 크기: {h}×{w}  |  opset: {opset}  |  출력: {output}')

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(output),
            input_names=['input'],
            output_names=output_names,
            opset_version=opset,
            dynamic_axes={
                'input':      {0: 'batch'},
                output_names[0]: {0: 'batch'},
            },
            do_constant_folding=True,
        )

    print(f'ONNX 저장 완료: {output}')

    # onnxruntime으로 검증
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
        dummy_np = np.zeros((1, 3, h, w), dtype=np.float32)
        out = sess.run(None, {'input': dummy_np})
        print(f'onnxruntime 검증 통과  출력 shape: {out[0].shape}  dtype: {out[0].dtype}')
    except ImportError:
        print('onnxruntime 미설치 — 검증 생략 (pip install onnxruntime)')
    except Exception as e:
        print(f'[경고] onnxruntime 검증 실패: {e}')


def main():
    parser = argparse.ArgumentParser(description='BiSeNetV2 pth → onnx 변환')
    parser.add_argument('--checkpoint',  required=True,
                        help='.pth 체크포인트 경로')
    parser.add_argument('--output',      default=None,
                        help='출력 .onnx 경로 (기본: 체크포인트와 같은 폴더에 저장)')
    parser.add_argument('--n_classes',   type=int, default=2,
                        help='클래스 수 (체크포인트에서 자동 감지됨)')
    parser.add_argument('--image_size',  type=int, nargs=2, default=[512, 1024],
                        metavar=('H', 'W'))
    parser.add_argument('--mode',        default='logits',
                        choices=['logits', 'argmax'],
                        help='logits: raw scores, argmax: 클래스 인덱스')
    parser.add_argument('--device',      default='cpu',
                        choices=['cpu', 'cuda'],
                        help='변환에 사용할 디바이스 (cpu 권장)')
    parser.add_argument('--opset',       type=int, default=12,
                        help='ONNX opset 버전 (기본: 12)')
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        print(f'오류: 체크포인트 파일이 없습니다 → {checkpoint}')
        sys.exit(1)

    if args.output:
        output = Path(args.output)
    else:
        output = checkpoint.parent / (checkpoint.stem + '.onnx')

    output.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')

    export(
        checkpoint=checkpoint,
        output=output,
        n_classes=args.n_classes,
        image_size=tuple(args.image_size),
        mode=args.mode,
        device=device,
        opset=args.opset,
    )


if __name__ == '__main__':
    main()
