#!/usr/bin/env python3
"""
학습된 모델로 이미지 / 디렉토리 / 동영상 추론

사용법:
  # 이미지 한 장
  python3 inference.py --checkpoint ./finetune_output/checkpoints/best.pth \
                       --input ./test.jpg --output ./result.png

  # 디렉토리 전체
  python3 inference.py --checkpoint ./finetune_output/checkpoints/best.pth \
                       --input ./images/ --output ./results/

  # 동영상
  python3 inference.py --checkpoint ./finetune_output/checkpoints/best.pth \
                       --input ./video.mp4 --output ./output.mp4
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2


COLORS = np.array([
    [0,   0,   0  ],   # 0: 배경
    [255, 0,   0  ],   # 1: 차선 (빨강)
    [0,   255, 0  ],   # 2: 정지선 (초록)
    [0,   0,   255],   # 3+
    [255, 255, 0  ],
], dtype=np.uint8)


class Inference:
    def __init__(self, checkpoint, n_classes=2, image_size=(512, 1024), device='cuda'):
        self.n_classes  = n_classes
        self.image_size = image_size
        self.device     = torch.device(device if torch.cuda.is_available() else 'cpu')

        model = BiSeNetV2(n_classes=n_classes, aux_mode='train')
        ckpt  = torch.load(checkpoint, map_location=self.device, weights_only=False)
        model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
        model.aux_mode = 'eval'
        model.to(self.device).eval()
        self.model = model
        print(f'모델 로드 완료: {checkpoint}  ({self.device})')

    def _preprocess(self, bgr_frame):
        h, w = bgr_frame.shape[:2]
        rgb  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.image_size[1], self.image_size[0]))
        img_f   = resized.astype(np.float32) / 255.0
        img_f   = (img_f - np.array([0.485,0.456,0.406])) / np.array([0.229,0.224,0.225])
        tensor  = torch.from_numpy(img_f.transpose(2,0,1)).float().unsqueeze(0).to(self.device)
        return tensor, (h, w)

    def _predict(self, tensor):
        with torch.no_grad():
            logits = self.model(tensor)[0]
        return logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    def _overlay(self, bgr_frame, mask_resized, alpha=0.5):
        colored = COLORS[np.clip(mask_resized, 0, len(COLORS)-1)]
        colored_bgr = cv2.cvtColor(colored, cv2.COLOR_RGB2BGR)
        return cv2.addWeighted(bgr_frame, 1-alpha, colored_bgr, alpha, 0)

    def predict_image(self, img_path, out_path=None, alpha=0.5):
        frame = cv2.imread(str(img_path))
        if frame is None:
            raise FileNotFoundError(f'이미지를 읽을 수 없습니다: {img_path}')

        tensor, (oh, ow) = self._preprocess(frame)
        pred = self._predict(tensor)
        mask = cv2.resize(pred, (ow, oh), interpolation=cv2.INTER_NEAREST)
        overlay = self._overlay(frame, mask, alpha)

        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            p = Path(out_path)
            cv2.imwrite(str(p), overlay)
            cv2.imwrite(str(p.parent / f'{p.stem}_mask{p.suffix}'), mask)

        return mask, overlay

    def predict_directory(self, in_dir, out_dir, alpha=0.5):
        in_path  = Path(in_dir)
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        files = sorted([f for ext in ('*.jpg','*.png','*.jpeg')
                        for f in in_path.glob(ext)])
        print(f'{len(files)}개 이미지 처리 중...')

        for f in tqdm(files):
            try:
                self.predict_image(f, out_path / f'{f.stem}_result.png', alpha)
            except Exception as e:
                print(f'  오류: {f.name} → {e}')

        print(f'완료: {out_path}')

    def predict_video(self, video_path, out_path, alpha=0.5, fps=None):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f'동영상을 열 수 없습니다: {video_path}')

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = fps or cap.get(cv2.CAP_PROP_FPS)

        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path),
                                 cv2.VideoWriter_fourcc(*'mp4v'),
                                 fps, (w, h))

        print(f'동영상 처리: {total} 프레임  {fps:.1f} FPS')
        with tqdm(total=total) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                tensor, (oh, ow) = self._preprocess(frame)
                pred    = self._predict(tensor)
                mask    = cv2.resize(pred, (ow, oh), interpolation=cv2.INTER_NEAREST)
                overlay = self._overlay(frame, mask, alpha)
                writer.write(overlay)
                pbar.update(1)

        cap.release()
        writer.release()
        print(f'저장 완료: {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--input',       required=True,
                        help='이미지 파일 / 디렉토리 / 동영상')
    parser.add_argument('--output',      required=True,
                        help='출력 파일 또는 디렉토리')
    parser.add_argument('--n_classes',   type=int,   default=2)
    parser.add_argument('--image_size',  type=int, nargs=2, default=[512, 1024])
    parser.add_argument('--alpha',       type=float, default=0.5,
                        help='오버레이 투명도 (0~1)')
    parser.add_argument('--device',      default='cuda', choices=['cuda','cpu'])
    parser.add_argument('--mode',        default='auto',
                        choices=['auto','image','directory','video'])
    args = parser.parse_args()

    engine = Inference(
        checkpoint=args.checkpoint,
        n_classes=args.n_classes,
        image_size=tuple(args.image_size),
        device=args.device,
    )

    inp  = Path(args.input)
    mode = args.mode
    if mode == 'auto':
        if inp.is_dir():
            mode = 'directory'
        elif inp.suffix.lower() in ('.mp4', '.avi', '.mov', '.mkv'):
            mode = 'video'
        else:
            mode = 'image'

    if mode == 'image':
        engine.predict_image(inp, args.output, args.alpha)
    elif mode == 'directory':
        engine.predict_directory(inp, args.output, args.alpha)
    elif mode == 'video':
        engine.predict_video(inp, args.output, args.alpha)

    print('추론 완료!')


if __name__ == '__main__':
    main()
