#!/usr/bin/env python3
"""
학습 후 모델 평가 및 시각화 스크립트

사용법:
  python3 diagnose.py \
      --checkpoint ./finetune_output/checkpoints/best.pth \
      --data_dir   ./output_2class/val \
      --output_dir ./diagnostics
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLBACKEND', 'Agg')

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2


class EvalDataset(Dataset):
    def __init__(self, data_dir, image_size=(512, 1024)):
        self.size = image_size
        images_dir = Path(data_dir) / 'images'
        masks_dir  = Path(data_dir) / 'masks'

        self.samples = []
        for mask_path in sorted(masks_dir.glob('*.png')):
            for ext in ['.jpg', '.png']:
                img_path = images_dir / f'{mask_path.stem}{ext}'
                if img_path.exists():
                    self.samples.append((img_path, mask_path))
                    break

        print(f'  평가 샘플: {len(self.samples)}개')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img  = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        img  = cv2.resize(img,  (self.size[1], self.size[0]))
        mask = cv2.resize(mask, (self.size[1], self.size[0]),
                          interpolation=cv2.INTER_NEAREST)

        img_f = img.astype(np.float32) / 255.0
        img_f = (img_f - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask.astype(np.int64))

        return img_t, mask_t, str(img_path)


def save_viz(img_np, p, t, n, colors, path):
    c_pred = colors[np.clip(p, 0, len(colors)-1)]
    overlay_pred = cv2.addWeighted(img_np, 0.6, c_pred, 0.4, 0)

    sample_ious = []
    for cls in range(n):
        inter = int(((p==cls)&(t==cls)).sum())
        union = int(((p==cls)|(t==cls)).sum())
        if union > 0:
            sample_ious.append(inter/union)
    sample_miou = np.mean(sample_ious) if sample_ious else 0.0

    if t is not None:
        c_gt = colors[np.clip(t, 0, len(colors)-1)]
        overlay_gt = cv2.addWeighted(img_np, 0.6, c_gt, 0.4, 0)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        for ax_row, (col_mask, overlay, title) in enumerate([
            (c_gt,   overlay_gt,   'GT Overlay'),
            (c_pred, overlay_pred, f'Pred Overlay  mIoU={sample_miou:.3f}'),
        ]):
            axes[ax_row, 0].imshow(img_np);   axes[ax_row, 0].set_title('Image');  axes[ax_row, 0].axis('off')
            axes[ax_row, 1].imshow(col_mask); axes[ax_row, 1].set_title('Mask');   axes[ax_row, 1].axis('off')
            axes[ax_row, 2].imshow(overlay);  axes[ax_row, 2].set_title(title);   axes[ax_row, 2].axis('off')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].imshow(img_np);       axes[0].set_title('Image'); axes[0].axis('off')
        axes[1].imshow(overlay_pred); axes[1].set_title(f'Pred  mIoU={sample_miou:.3f}'); axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()


def run_extra_viz(model, device, extra_dir: Path, viz_dir: Path,
                  image_size, n_classes, num_viz, colors):
    images_dir = extra_dir / 'images'
    masks_dir  = extra_dir / 'masks'
    has_masks  = masks_dir.exists()

    img_paths = sorted(images_dir.glob('*.jpg')) + sorted(images_dir.glob('*.png'))
    img_paths = img_paths[:num_viz]
    if not img_paths:
        print(f'  extra_viz_dir 이미지 없음: {images_dir}')
        return

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    h, w = image_size

    print(f'\nBFMC 추가 시각화: {len(img_paths)}장')
    for i, img_path in enumerate(tqdm(img_paths, desc='extra viz')):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = cv2.resize(rgb, (w, h))

        img_f = rgb_resized.astype(np.float32) / 255.0
        img_f = (img_f - mean) / std
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

        with torch.no_grad():
            p = model(img_t)[0].argmax(dim=1)[0].cpu().numpy()

        t = None
        if has_masks:
            mask_path = masks_dir / f'{img_path.stem}.png'
            if mask_path.exists():
                t = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                t = cv2.resize(t, (w, h), interpolation=cv2.INTER_NEAREST)

        save_viz(rgb_resized, p, t, n_classes, colors,
                 viz_dir / f'bfmc_{i:03d}.png')


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # train 모드로 로드 (aux 헤드 포함) 후 eval 모드로 전환
    model = BiSeNetV2(n_classes=args.n_classes, aux_mode='train')
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False)
    model.aux_mode = 'eval'
    model.to(device).eval()
    print(f'체크포인트 로드: {args.checkpoint}  (epoch {ckpt.get("epoch", "?")})')

    dataset = EvalDataset(args.data_dir, tuple(args.image_size))
    loader  = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    out_dir = Path(args.output_dir)
    viz_dir = out_dir / 'visualizations'
    viz_dir.mkdir(parents=True, exist_ok=True)

    n = args.n_classes
    iou_sum    = np.zeros(n)
    iou_count  = np.zeros(n)
    biou_sum   = np.zeros(n)   # Boundary IoU
    biou_count = np.zeros(n)
    conf_mat   = np.zeros((n, n), dtype=np.int64)
    total_correct = total_pixels = 0
    infer_time = 0.0            # 순수 모델 추론 시간(초)

    colors = np.array([[0,0,0],[255,0,0],[0,255,0],[0,0,255],[255,255,0]], dtype=np.uint8)
    viz_count  = 0
    bnd_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    with torch.no_grad():
        for imgs, masks, img_paths in tqdm(loader, desc='평가 중'):
            imgs  = imgs.to(device)
            masks = masks.to(device)

            # ── 순수 추론 시간 측정 ──────────────────────────────
            t0 = time.perf_counter()
            preds = model(imgs)[0].argmax(dim=1)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            infer_time += time.perf_counter() - t0
            # ─────────────────────────────────────────────────────

            total_correct += (preds == masks).sum().item()
            total_pixels  += masks.numel()

            p = preds[0].cpu().numpy()
            t = masks[0].cpu().numpy()

            for cls in range(n):
                inter = int(((p == cls) & (t == cls)).sum())
                union = int(((p == cls) | (t == cls)).sum())
                if union > 0:
                    iou_sum[cls]   += inter / union
                    iou_count[cls] += 1

                # Boundary IoU: dilation - erosion 으로 경계 픽셀 추출
                pm = (p == cls).astype(np.uint8)
                tm = (t == cls).astype(np.uint8)
                pb = cv2.dilate(pm, bnd_kernel) - cv2.erode(pm, bnd_kernel)
                tb = cv2.dilate(tm, bnd_kernel) - cv2.erode(tm, bnd_kernel)
                b_inter = int(((pb > 0) & (tb > 0)).sum())
                b_union = int(((pb > 0) | (tb > 0)).sum())
                if b_union > 0:
                    biou_sum[cls]   += b_inter / b_union
                    biou_count[cls] += 1

            for tc in range(n):
                for pc in range(n):
                    conf_mat[tc, pc] += int(((t == tc) & (p == pc)).sum())

            if viz_count < args.num_viz:
                img_np = imgs[0].cpu().numpy().transpose(1, 2, 0)
                img_np = np.clip((img_np * np.array([0.229,0.224,0.225])
                                  + np.array([0.485,0.456,0.406])) * 255, 0, 255).astype(np.uint8)
                save_viz(img_np, p, t, n, colors, viz_dir / f'viz_{viz_count:03d}.png')
                viz_count += 1

    # ── 지표 계산 ─────────────────────────────────────────────────
    class_iou  = iou_sum  / (iou_count  + 1e-8)
    class_biou = biou_sum / (biou_count + 1e-8)
    miou       = float(np.nanmean(class_iou))
    mbiou      = float(np.nanmean(class_biou))
    pixel_acc  = total_correct / total_pixels

    precision  = np.zeros(n)
    recall     = np.zeros(n)
    class_acc  = np.zeros(n)   # per-class pixel accuracy (mAcc 계산용)
    for cls in range(n):
        tp = conf_mat[cls, cls]
        fp = conf_mat[:, cls].sum() - tp
        fn = conf_mat[cls, :].sum() - tp
        gt_total = conf_mat[cls, :].sum()
        precision[cls]  = tp / (tp + fp + 1e-8)
        recall[cls]     = tp / (tp + fn + 1e-8)
        class_acc[cls]  = tp / (gt_total + 1e-8)  # 해당 클래스 GT 중 맞춘 비율

    f1       = 2 * precision * recall / (precision + recall + 1e-8)
    mean_f1  = float(np.nanmean(f1))
    macc     = float(np.nanmean(class_acc))

    n_samples  = len(dataset)
    fps        = n_samples / infer_time if infer_time > 0 else 0.0
    latency_ms = (infer_time / n_samples * 1000) if n_samples > 0 else 0.0

    # ── 출력 ──────────────────────────────────────────────────────
    W = 62
    print(f'\n{"="*W}')
    print('  [지표 설명]')
    print(f'  {"Pixel Accuracy":<16}: 전체 픽셀 중 맞춘 비율. 배경이 많으면 과대평가됨.')
    print(f'  {"mAcc":<16}: 클래스별 픽셀 accuracy 평균. 클래스 불균형에 강건.')
    print(f'  {"mIoU":<16}: 예측/정답 교집합÷합집합 평균. 세그멘테이션 표준 지표.')
    print(f'  {"mean F1 (Dice)":<16}: 2×P×R/(P+R). 얇고 희소한 차선에 mIoU보다 민감.')
    print(f'  {"mean B-IoU":<16}: 경계 픽셀만 평가. 차선 윤곽 정밀도에 특화.')
    print(f'  {"FPS / Latency":<16}: 초당 처리 프레임수 / 1장 처리 시간.')
    print(f'{"="*W}')
    print(f'  Pixel Accuracy  : {pixel_acc:.4f}')
    print(f'  mAcc            : {macc:.4f}')
    print(f'  mIoU            : {miou:.4f}')
    print(f'  mean F1 (Dice)  : {mean_f1:.4f}')
    print(f'  mean B-IoU      : {mbiou:.4f}')
    print(f'  FPS             : {fps:.1f}  (latency {latency_ms:.1f} ms/frame)')
    print(f'{"="*W}')
    print(f'  {"클래스":<12} {"IoU(6f)":>10} {"B-IoU":>7} {"Precision":>10} {"Recall":>8} {"F1":>7} {"Acc":>7}')
    print(f'  {"-"*(W-2)}')
    for cls in range(n):
        name = '배경' if cls == 0 else f'차선(cls{cls})'
        print(f'  {name:<12} {class_iou[cls]:>10.6f} {class_biou[cls]:>7.4f}'
              f' {precision[cls]:>10.4f} {recall[cls]:>8.4f}'
              f' {f1[cls]:>7.4f} {class_acc[cls]:>7.4f}')

    # IoU 누산 raw 값 출력 (반올림 버그 디버그용)
    print(f'\n  [IoU raw 누산값]')
    print(f'  {"클래스":<12} {"iou_sum":>12} {"iou_count":>10} {"GT픽셀(전체)":>14} {"Pred픽셀(전체)":>16}')
    for cls in range(n):
        gt_px   = int(conf_mat[cls, :].sum())
        pred_px = int(conf_mat[:, cls].sum())
        name = '배경' if cls == 0 else f'차선(cls{cls})'
        print(f'  {name:<12} {iou_sum[cls]:>12.4f} {iou_count[cls]:>10.0f}'
              f' {gt_px:>14,} {pred_px:>16,}')

    # confusion matrix 이미지 저장
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(conf_mat, cmap='Blues')
    plt.colorbar(im, ax=ax)
    thresh = conf_mat.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(conf_mat[i, j]), ha='center', va='center',
                    color='white' if conf_mat[i, j] > thresh else 'black')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Ground Truth')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(out_dir / 'confusion_matrix.png', dpi=150)
    plt.close()

    metrics = {
        'pixel_accuracy': pixel_acc,
        'macc':           macc,
        'miou':           miou,
        'mean_f1':        mean_f1,
        'mean_biou':      mbiou,
        'fps':            fps,
        'latency_ms':     latency_ms,
        'per_class': {
            f'class_{c}': {
                'iou':       float(class_iou[c]),
                'biou':      float(class_biou[c]),
                'precision': float(precision[c]),
                'recall':    float(recall[c]),
                'f1':        float(f1[c]),
                'acc':       float(class_acc[c]),
            }
            for c in range(n)
        },
        'confusion_matrix': conf_mat.tolist(),
    }
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # BFMC 추가 시각화
    if args.extra_viz_dir:
        run_extra_viz(model, device, Path(args.extra_viz_dir), viz_dir,
                      tuple(args.image_size), n, args.num_extra_viz, colors)

    print(f'\n결과 저장: {out_dir}')
    print(f'  metrics.json, confusion_matrix.png, visualizations/ ({viz_count}장 + extra)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',  required=True,
                        help='평가할 체크포인트 경로')
    parser.add_argument('--data_dir',    default='./output_2class/val',
                        help='평가 데이터 디렉토리 (images/ masks/ 포함)')
    parser.add_argument('--output_dir',  default='./diagnostics')
    parser.add_argument('--n_classes',   type=int,   default=2)
    parser.add_argument('--image_size',  type=int, nargs=2, default=[512, 1024])
    parser.add_argument('--num_viz',       type=int, default=20,
                        help='시각화할 샘플 수')
    parser.add_argument('--extra_viz_dir', default=None,
                        help='추가 시각화 디렉토리 (images/ 포함, masks/ 있으면 GT도 표시)')
    parser.add_argument('--num_extra_viz', type=int, default=20,
                        help='추가 시각화 샘플 수')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
