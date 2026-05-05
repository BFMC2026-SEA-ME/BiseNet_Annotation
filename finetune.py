#!/usr/bin/env python3
"""
STEP 4: BiSeNet 파인튜닝

기존 bisenet-0204.pth 를 초기 가중치로 사용해 새 데이터로 추가 학습한다.

사용법:
  python3 finetune.py \
      --base_model ../bisenet-0204.pth \
      --train_dir  ./dataset/train \
      --val_dir    ./dataset/val \
      --output     ./finetune_output \
      --epochs     30
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2


# ── 데이터셋 ──────────────────────────────────────────────────────────────────
class LaneDataset(Dataset):
    def __init__(self, root: Path, image_size: tuple, augment: bool = False):
        self.img_dir  = root / 'images'
        self.mask_dir = root / 'masks'
        self.size     = image_size  # (H, W)
        self.augment  = augment

        self.samples = []
        for mask_path in sorted(self.mask_dir.glob('*.png')):
            img_path = self.img_dir / f'{mask_path.stem}.jpg'
            if not img_path.exists():
                img_path = self.img_dir / f'{mask_path.stem}.png'
            if img_path.exists():
                self.samples.append((img_path, mask_path))

        print(f'  {"train" if augment else "val"}: {len(self.samples)}개')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img  = cv2.imread(str(img_path))
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        img  = cv2.resize(img,  (self.size[1], self.size[0]))
        mask = cv2.resize(mask, (self.size[1], self.size[0]),
                          interpolation=cv2.INTER_NEAREST)

        if self.augment:
            img, mask = self._augment(img, mask)

        # ImageNet 정규화
        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()

        # 마스크: 픽셀값을 그대로 유지 (0=배경, 1=차선, 2=정지선)
        mask = torch.from_numpy(mask.astype(np.int64))
        return img, mask

    def _augment(self, img: np.ndarray, mask: np.ndarray):
        # 1. 좌우 반전
        if np.random.rand() > 0.5:
            img  = cv2.flip(img,  1)
            mask = cv2.flip(mask, 1)

        # 2. 밝기/대비
        alpha = np.random.uniform(0.6, 1.4)
        beta  = np.random.randint(-40, 40)
        img   = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 3. Hue/Saturation (색조·채도 변화 → 날씨, 노면 색상)
        if np.random.rand() > 0.4:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-15, 15)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(0.7, 1.3), 0, 255)
            img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)

        # 4. Gaussian blur (모션 블러, 초점 흔들림)
        if np.random.rand() > 0.5:
            ksize = np.random.choice([3, 5])
            img   = cv2.GaussianBlur(img, (ksize, ksize), 0)

        # 5. 작은 회전 (±10°, 카메라 틸팅)
        if np.random.rand() > 0.5:
            h, w  = img.shape[:2]
            angle = np.random.uniform(-10, 10)
            M     = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img   = cv2.warpAffine(img,  M, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
            mask  = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # 6. Gaussian 노이즈
        if np.random.rand() > 0.5:
            noise = np.random.randn(*img.shape).astype(np.float32) * 12
            img   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img, mask


# ── 학습 ─────────────────────────────────────────────────────────────────────
def compute_miou(preds: torch.Tensor, targets: torch.Tensor, n_classes: int = 2) -> float:
    iou_sum = 0.0
    for cls in range(n_classes):
        pred_c = (preds == cls)
        tgt_c  = (targets == cls)
        inter  = (pred_c & tgt_c).sum().item()
        union  = (pred_c | tgt_c).sum().item()
        if union > 0:
            iou_sum += inter / union
    return iou_sum / n_classes


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── 모델 로드 ──
    model = BiSeNetV2(n_classes=args.n_classes, aux_mode='train')

    ckpt = torch.load(args.base_model, map_location=device, weights_only=False)
    sd   = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    # head/aux는 n_classes 또는 아키텍처가 달라 size mismatch 발생 → backbone만 로드
    backbone_sd = {k: v for k, v in sd.items()
                   if not k.startswith('head') and not k.startswith('aux')}
    missing, unexpected = model.load_state_dict(backbone_sd, strict=False)
    print(f'  backbone 로드: {len(backbone_sd)}개 / head·aux는 새로 초기화')
    model.to(device)
    print(f'기존 가중치 로드: {args.base_model}')

    # ── 데이터 ──
    h, w      = args.image_size
    train_ds  = LaneDataset(Path(args.train_dir), (h, w), augment=True)
    val_ds    = LaneDataset(Path(args.val_dir),   (h, w), augment=False) if args.val_dir else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2) if val_ds else None

    # ── 옵티마이저 ──
    # 파인튜닝: backbone은 낮은 LR, head는 높은 LR
    backbone_params = []
    head_params     = []
    for name, param in model.named_parameters():
        if 'head' in name or 'aux' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': args.lr * 0.1},
        {'params': head_params,     'lr': args.lr},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    criterion = nn.CrossEntropyLoss()

    # ── 출력 디렉토리 ──
    out_dir  = Path(args.output)
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_miou   = 0.0
    best_path   = ckpt_dir / 'best.pth'

    print(f'\n학습 시작: {args.epochs} epochs, batch={args.batch_size}, lr={args.lr}')

    for epoch in range(args.epochs):
        # ── train ──
        model.train()
        model.aux_mode = 'train'
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1:02d}/{args.epochs}')
        for imgs, masks in pbar:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()

            outputs  = model(imgs)
            logits   = outputs[0]
            loss     = criterion(logits, masks)

            # auxiliary 손실 (BiSeNetV2 train 모드)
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

        # ── val ──
        miou = 0.0
        if val_loader:
            model.eval()
            model.aux_mode = 'eval'
            miou_sum = 0.0
            with torch.no_grad():
                for imgs, masks in val_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    preds = model(imgs)[0].argmax(dim=1)
                    miou_sum += compute_miou(preds, masks, args.n_classes)
            miou = miou_sum / len(val_loader)
            print(f'  loss={avg_loss:.4f}  val_mIoU={miou:.4f}')
        else:
            print(f'  loss={avg_loss:.4f}')

        scheduler.step()

        # best 저장
        if miou >= best_miou:
            best_miou = miou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_miou': best_miou,
                'args': vars(args),
            }, best_path)
            print(f'  ✓ best 저장: mIoU={best_miou:.4f}')

        # 주기적 체크포인트
        if (epoch + 1) % args.save_interval == 0:
            ep_path = ckpt_dir / f'epoch_{epoch+1:03d}.pth'
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict()}, ep_path)

    # 최종 저장
    final_path = out_dir / 'finetuned.pth'
    torch.save({'epoch': args.epochs, 'model_state_dict': model.state_dict()}, final_path)
    print(f'\n학습 완료!')
    print(f'  최종 모델: {final_path}')
    print(f'  best 모델: {best_path}  (mIoU={best_miou:.4f})')
    print(f'\n사용법:')
    print(f'  python3 ../inference/detector.py 에서 model_path={final_path} 로 교체')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_model',    default='./bisenet-0204.pth',
                        help='파인튜닝 시작 가중치')
    parser.add_argument('--train_dir',     default='./output/train')
    parser.add_argument('--val_dir',       default='./output/val')
    parser.add_argument('--output',        default='./finetune_output')
    parser.add_argument('--n_classes',     type=int,   default=2)
    parser.add_argument('--epochs',        type=int,   default=30)
    parser.add_argument('--batch_size',    type=int,   default=4)
    parser.add_argument('--lr',            type=float, default=1e-4,
                        help='파인튜닝 LR (처음 학습보다 낮게)')
    parser.add_argument('--image_size',    type=int, nargs=2, default=[352, 640],
                        help='(H W), 32의 배수')
    parser.add_argument('--save_interval', type=int,   default=10)
    args = parser.parse_args()

    train(args)


if __name__ == '__main__':
    main()
