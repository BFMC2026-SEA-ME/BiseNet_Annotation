#!/usr/bin/env python3
"""
처음부터 학습 (scratch training)

사전학습 가중치 없이 우리 데이터셋만으로 BiSeNetV2를 학습한다.

사용법:
  python3 train.py \
      --train_dir ./output_2class/train \
      --val_dir   ./output_2class/val \
      --output    ./train_output
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2


# ── 데이터셋 ──────────────────────────────────────────────────────────────────
class LaneDataset(Dataset):
    def __init__(self, roots, image_size: tuple, augment: bool = False):
        if isinstance(roots, (str, Path)):
            roots = [roots]
        self.size    = image_size
        self.augment = augment

        self.samples = []
        for root in roots:
            root     = Path(root)
            img_dir  = root / 'images'
            mask_dir = root / 'masks'
            for mask_path in sorted(mask_dir.glob('*.png')):
                img_path = img_dir / f'{mask_path.stem}.jpg'
                if not img_path.exists():
                    img_path = img_dir / f'{mask_path.stem}.png'
                if img_path.exists():
                    self.samples.append((img_path, mask_path))

        label = 'train' if augment else 'val'
        print(f'  {label}: {len(self.samples)}개  (디렉토리 {len(roots)}개)')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img  = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        img  = cv2.resize(img,  (self.size[1], self.size[0]))
        mask = cv2.resize(mask, (self.size[1], self.size[0]),
                          interpolation=cv2.INTER_NEAREST)

        if self.augment:
            img, mask = self._augment(img, mask)

        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        return torch.from_numpy(img.transpose(2, 0, 1)).float(), \
               torch.from_numpy(mask.astype(np.int64))

    def _augment(self, img, mask):
        if np.random.rand() > 0.5:
            img  = cv2.flip(img,  1)
            mask = cv2.flip(mask, 1)

        alpha = np.random.uniform(0.6, 1.4)
        beta  = np.random.randint(-40, 40)
        img   = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        if np.random.rand() > 0.4:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-15, 15)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.7, 1.3), 0, 255)
            img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)

        if np.random.rand() > 0.5:
            ksize = np.random.choice([3, 5])
            img   = cv2.GaussianBlur(img, (ksize, ksize), 0)

        if np.random.rand() > 0.5:
            h, w  = img.shape[:2]
            angle = np.random.uniform(-10, 10)
            M     = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img   = cv2.warpAffine(img,  M, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
            mask  = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if np.random.rand() > 0.5:
            noise = np.random.randn(*img.shape).astype(np.float32) * 12
            img   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        if np.random.rand() > 0.5:
            h, w = img.shape[:2]
            d    = 0.08
            pts1 = np.float32([[0,0],[w,0],[w,h],[0,h]])
            pts2 = np.float32([
                [w*np.random.uniform(0, d),   h*np.random.uniform(0, d)],
                [w*np.random.uniform(1-d, 1), h*np.random.uniform(0, d)],
                [w*np.random.uniform(1-d, 1), h*np.random.uniform(1-d, 1)],
                [w*np.random.uniform(0, d),   h*np.random.uniform(1-d, 1)],
            ])
            M    = cv2.getPerspectiveTransform(pts1, pts2)
            img  = cv2.warpPerspective(img,  M, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if np.random.rand() > 0.5:
            h, w  = img.shape[:2]
            eh    = np.random.randint(h // 8, h // 4)
            ew    = np.random.randint(w // 8, w // 4)
            ey    = np.random.randint(0, h - eh)
            ex    = np.random.randint(0, w - ew)
            img[ey:ey+eh, ex:ex+ew] = np.random.randint(0, 255, (eh, ew, 3), dtype=np.uint8)

        return img, mask


# ── 손실 함수 ─────────────────────────────────────────────────────────────────
class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        n_classes = logits.shape[1]
        probs = torch.softmax(logits, dim=1)
        dice  = 0.0
        for cls in range(n_classes):
            pred  = probs[:, cls]
            tgt   = (targets == cls).float()
            inter = (pred * tgt).sum()
            union = pred.sum() + tgt.sum()
            dice += (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice / n_classes


class CombinedLoss(nn.Module):
    def __init__(self, weight=None, dice_weight: float = 0.5):
        super().__init__()
        self.ce          = nn.CrossEntropyLoss(weight=weight)
        self.dice        = DiceLoss()
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        return (1 - self.dice_weight) * self.ce(logits, targets) \
             + self.dice_weight       * self.dice(logits, targets)


# ── mIoU ─────────────────────────────────────────────────────────────────────
def compute_miou_batch(preds, targets, iou_sum, iou_count):
    for cls in range(iou_sum.shape[0]):
        inter = ((preds == cls) & (targets == cls)).sum().item()
        union = ((preds == cls) | (targets == cls)).sum().item()
        if union > 0:
            iou_sum[cls]   += inter / union
            iou_count[cls] += 1


# ── 학습 ─────────────────────────────────────────────────────────────────────
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── 모델: 랜덤 초기화 ──
    model = BiSeNetV2(n_classes=args.n_classes, aux_mode='train')
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'모델 파라미터: {total_params:,}개  (랜덤 초기화)')

    # ── 데이터 ──
    h, w     = args.image_size
    train_ds = LaneDataset(args.train_dir, (h, w), augment=True)
    val_ds   = LaneDataset(args.val_dir,   (h, w), augment=False) if args.val_dir else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True) if val_ds else None

    # ── 옵티마이저: BN/bias는 weight_decay=0, head/aux는 lr*10 ──
    wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = 'head' in name or 'aux' in name
        is_nowd = param.ndim == 1
        if is_head and not is_nowd:
            lr_mul_wd_params.append(param)
        elif is_head and is_nowd:
            lr_mul_nowd_params.append(param)
        elif not is_nowd:
            wd_params.append(param)
        else:
            nowd_params.append(param)

    optimizer = optim.AdamW([
        {'params': wd_params,         'lr': args.lr,      'weight_decay': args.weight_decay},
        {'params': nowd_params,        'lr': args.lr,      'weight_decay': 0},
        {'params': lr_mul_wd_params,   'lr': args.lr * 10, 'weight_decay': args.weight_decay},
        {'params': lr_mul_nowd_params, 'lr': args.lr * 10, 'weight_decay': 0},
    ])

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    weight    = torch.tensor(args.class_weights).to(device)
    criterion = CombinedLoss(weight=weight, dice_weight=0.5)

    out_dir  = Path(args.output)
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_miou   = 0.0
    best_path   = ckpt_dir / 'best.pth'
    start_epoch = 0

    # ── 재개 ──
    if args.resume:
        ckpt_r = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_r['model_state_dict'])
        optimizer.load_state_dict(ckpt_r['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt_r['scheduler_state_dict'])
        start_epoch = ckpt_r['epoch'] + 1
        best_miou   = ckpt_r.get('best_miou', 0.0)
        print(f'학습 재개: epoch {start_epoch}  best_mIoU={best_miou:.4f}')

    print(f'\n학습 시작 (scratch): {args.epochs} epochs, batch={args.batch_size}, lr={args.lr}')

    train_start = time.time()
    epoch_times = []

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # ── train ──
        model.train()
        model.aux_mode = 'train'
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1:03d}/{args.epochs}')
        for imgs, masks in pbar:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()

            outputs = model(imgs)
            loss    = criterion(outputs[0], masks)

            if len(outputs) > 1:
                for aux_out in outputs[1:]:
                    if aux_out.shape[2:] != masks.shape[1:]:
                        aux_out = torch.nn.functional.interpolate(
                            aux_out, size=masks.shape[1:], mode='bilinear', align_corners=False)
                    loss = loss + 0.4 * criterion(aux_out, masks)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        scheduler.step()

        # ── val ──
        miou = 0.0
        if val_loader:
            model.eval()
            model.aux_mode = 'eval'
            iou_sum   = torch.zeros(args.n_classes)
            iou_count = torch.zeros(args.n_classes)
            with torch.no_grad():
                for imgs, masks in val_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    preds = model(imgs)[0].argmax(dim=1)
                    compute_miou_batch(preds.cpu(), masks.cpu(), iou_sum, iou_count)
            miou = (iou_sum / (iou_count + 1e-8)).mean().item()

        # ── 시간 ──
        epoch_elapsed = time.time() - epoch_start
        epoch_times.append(epoch_elapsed)
        eta_sec       = (sum(epoch_times) / len(epoch_times)) * (args.epochs - epoch - 1)
        total_elapsed = time.time() - train_start

        def fmt_time(sec):
            h, m, s = int(sec//3600), int((sec%3600)//60), int(sec%60)
            return f'{h:02d}:{m:02d}:{s:02d}' if h > 0 else f'{m:02d}:{s:02d}'

        if val_loader:
            print(f'  loss={avg_loss:.4f}  val_mIoU={miou:.4f}'
                  f'  | 에폭:{fmt_time(epoch_elapsed)}  경과:{fmt_time(total_elapsed)}'
                  f'  남은시간:{fmt_time(eta_sec)}')
        else:
            print(f'  loss={avg_loss:.4f}'
                  f'  | 에폭:{fmt_time(epoch_elapsed)}  경과:{fmt_time(total_elapsed)}'
                  f'  남은시간:{fmt_time(eta_sec)}')

        if miou > best_miou:
            best_miou = miou
            torch.save({
                'epoch': epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_miou': best_miou,
                'args': vars(args),
            }, best_path)
            print(f'  ✓ best 저장: mIoU={best_miou:.4f}')

        if (epoch + 1) % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_miou': best_miou,
            }, ckpt_dir / f'epoch_{epoch+1:03d}.pth')

    total_time = fmt_time(time.time() - train_start)
    print(f'\n학습 완료!  총 소요 시간: {total_time}')
    print(f'  best 모델: {best_path}  (mIoU={best_miou:.4f})')

    # ONNX 변환
    print('\nONNX 변환 중...')
    try:
        onnx_path = out_dir / 'best.onnx'
        model.eval()
        model.aux_mode = 'eval'
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        dummy = torch.zeros(1, 3, h, w).to(device)
        torch.onnx.export(
            model, dummy, str(onnx_path),
            input_names=['input'], output_names=['output'],
            opset_version=11,
            dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        )
        print(f'  best.onnx: {onnx_path}')
    except Exception as e:
        print(f'  ONNX 변환 실패: {e}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir',     nargs='+', default=['./output_2class/train'],
                        help='학습 디렉토리 (여러 개 가능)')
    parser.add_argument('--val_dir',       nargs='+', default=None,
                        help='검증 디렉토리 (여러 개 가능, 생략 가능)')
    parser.add_argument('--output',        default='./train_output')
    parser.add_argument('--n_classes',     type=int,   default=2)
    parser.add_argument('--epochs',        type=int,   default=300,
                        help='scratch 학습은 epoch을 충분히 줘야 수렴')
    parser.add_argument('--batch_size',    type=int,   default=8)
    parser.add_argument('--lr',            type=float, default=5e-3)
    parser.add_argument('--weight_decay',  type=float, default=5e-4)
    parser.add_argument('--class_weights', type=float, nargs='+', default=[1.0, 12.0])
    parser.add_argument('--image_size',    type=int,   nargs=2, default=[512, 1024],
                        help='(H W), 32의 배수')
    parser.add_argument('--save_interval', type=int,   default=10)
    parser.add_argument('--resume',        default=None,
                        help='체크포인트 경로 (이어서 학습할 때 사용)')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
