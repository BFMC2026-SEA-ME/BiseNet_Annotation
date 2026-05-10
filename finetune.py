#!/usr/bin/env python3
"""
BiSeNet 파인튜닝 v2 — 적응형 하이퍼파라미터 + 도메인별 val 로깅

기존 가중치를 초기값으로 사용해 새 데이터로 추가 학습한다.

적응형 기능:
  - LR warmup + CosineAnnealing
  - Adaptive class weights  (val IoU 낮은 클래스 → 가중치 자동 증가)
  - Progressive augmentation (초반 약하게 → 후반 강하게)
  - Adaptive dice weight    (CE 비중 → Dice 비중으로 점진 전환)
  - Early stopping
  - Gradient clipping
  - Per-domain validation 로깅 + weighted best 저장

사용법:
  python3 finetune.py \
      --base_model ./train_output/checkpoints/best.pth \
      --train_dir  ./output_3class/train \
      --val_dir    ./output_3class/val \
      --output     ./finetune_output \
      --epochs     100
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
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2


# ── 유틸 ──────────────────────────────────────────────────────────────────────
def _domain_name(path: str) -> str:
    """디렉토리 경로의 마지막 두 단계를 '_'로 합쳐 도메인 이름 반환."""
    p = Path(path)
    return f'{p.parent.name}_{p.name}'


# ── 데이터셋 ──────────────────────────────────────────────────────────────────
class LaneDataset(Dataset):
    def __init__(self, roots, image_size: tuple, augment: bool = False):
        if isinstance(roots, (str, Path)):
            roots = [roots]
        self.roots    = [Path(r) for r in roots]
        self.size     = image_size
        self.augment  = augment
        self.strength = 0.5  # progressive augmentation (0.0 ~ 1.5)

        self.samples    = []
        self.domain_ids = []   # 각 샘플이 속한 도메인 인덱스 (roots 순서)
        for domain_idx, root in enumerate(self.roots):
            img_dir  = root / 'images'
            mask_dir = root / 'masks'
            for mask_path in sorted(mask_dir.glob('*.png')):
                img_path = img_dir / f'{mask_path.stem}.jpg'
                if not img_path.exists():
                    img_path = img_dir / f'{mask_path.stem}.png'
                if img_path.exists():
                    self.samples.append((img_path, mask_path))
                    self.domain_ids.append(domain_idx)

        label = 'train' if augment else 'val'
        print(f'  {label}: {len(self.samples)}개  (디렉토리 {len(self.roots)}개)')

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
        s = self.strength  # 0.0(약) ~ 1.5(강)

        # 항상 적용: horizontal flip
        if np.random.rand() > 0.5:
            img  = cv2.flip(img,  1)
            mask = cv2.flip(mask, 1)

        # brightness / contrast
        alpha = np.random.uniform(1.0 - 0.4*s, 1.0 + 0.4*s)
        beta  = np.random.randint(int(-40*s), int(40*s) + 1)
        img   = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # HSV jitter
        if np.random.rand() > max(0.1, 0.4 - 0.1*s):
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + np.random.uniform(-15*s, 15*s)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * np.random.uniform(1.0 - 0.3*s, 1.0 + 0.3*s), 0, 255)
            img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)

        # Gaussian blur
        if np.random.rand() > 0.5:
            ksize = np.random.choice([3, 5] if s < 1.0 else [3, 5, 7])
            img   = cv2.GaussianBlur(img, (ksize, ksize), 0)

        # Rotation
        if np.random.rand() > 0.5:
            h, w  = img.shape[:2]
            angle = np.random.uniform(-10*s, 10*s)
            M     = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img   = cv2.warpAffine(img,  M, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
            mask  = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Gaussian noise
        if np.random.rand() > 0.5:
            noise = np.random.randn(*img.shape).astype(np.float32) * (12 * s)
            img   = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # Perspective transform
        if s > 0.3 and np.random.rand() > 0.5:
            h, w = img.shape[:2]
            d    = 0.04 + 0.06 * s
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

        # Random Erasing (강도 높을 때만)
        if s > 0.5 and np.random.rand() > 0.5:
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
    def __init__(self, weight=None, dice_weight: float = 0.3):
        super().__init__()
        self.ce          = nn.CrossEntropyLoss(weight=weight)
        self.dice        = DiceLoss()
        self.dice_weight = dice_weight

    def update_dice_weight(self, dice_weight: float):
        self.dice_weight = float(np.clip(dice_weight, 0.0, 1.0))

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


def evaluate(model, val_loader, device, n_classes):
    """val 전체를 돌며 per-class IoU 반환."""
    model.eval()
    model.aux_mode = 'eval'
    iou_sum   = torch.zeros(n_classes)
    iou_count = torch.zeros(n_classes)
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)[0].argmax(dim=1)
            compute_miou_batch(preds.cpu(), masks.cpu(), iou_sum, iou_count)
    return (iou_sum / (iou_count + 1e-8)).numpy()


# ── best score 계산 ───────────────────────────────────────────────────────────
def compute_best_score(domain_mious: dict, mode: str, bfmc_keywords: list) -> float:
    """best 모델 저장 기준 점수 계산 (mode: avg / weighted / bfmc_only)."""
    if not domain_mious:
        return 0.0
    bfmc_vals  = [v for k, v in domain_mious.items() if any(kw in k for kw in bfmc_keywords)]
    other_vals = [v for k, v in domain_mious.items() if not any(kw in k for kw in bfmc_keywords)]
    if mode == 'avg':
        return float(np.mean(list(domain_mious.values())))
    elif mode == 'weighted':
        bfmc_avg  = float(np.mean(bfmc_vals))  if bfmc_vals  else 0.0
        other_avg = float(np.mean(other_vals)) if other_vals else 0.0
        return bfmc_avg * 0.6 + other_avg * 0.4
    elif mode == 'bfmc_only':
        return float(np.mean(bfmc_vals)) if bfmc_vals else 0.0
    return float(np.mean(list(domain_mious.values())))


# ── Adaptive class weights ────────────────────────────────────────────────────
def adapt_weights(current_weights: np.ndarray, per_class_iou: np.ndarray,
                  alpha: float = 0.3, min_w: float = 0.5, max_w: float = 10.0) -> np.ndarray:
    """
    IoU가 낮은 클래스에 더 높은 가중치 부여.
    class 0(배경)은 항상 1.0으로 고정.
    EMA로 급격한 변화 방지.
    """
    inv_iou = 1.0 / (per_class_iou + 1e-6)
    scale   = current_weights[1:].mean() / (inv_iou[1:].mean() + 1e-8)
    target  = np.concatenate([[1.0], inv_iou[1:] * scale])
    target  = np.clip(target, min_w, max_w)
    new_w   = (1 - alpha) * current_weights + alpha * target
    new_w[0] = 1.0
    return new_w


# ── WeightedRandomSampler ────────────────────────────────────────────────────
def make_domain_sampler(dataset: LaneDataset, bfmc_keywords: list,
                        bfmc_weight: float = 0.6) -> WeightedRandomSampler:
    """
    BFMC 도메인 샘플에 높은 가중치를 부여하는 WeightedRandomSampler 생성.
    전체 epoch당 샘플 수는 len(dataset)으로 고정 (replacement=True).
    """
    domain_names = [_domain_name(str(r)) for r in dataset.roots]
    is_bfmc      = [any(kw in name for kw in bfmc_keywords) for name in domain_names]

    n_bfmc  = sum(is_bfmc)
    n_other = len(is_bfmc) - n_bfmc

    # 도메인 단위 확률 → 샘플 단위 가중치로 변환
    domain_w = []
    for flag in is_bfmc:
        if flag:
            domain_w.append(bfmc_weight / n_bfmc       if n_bfmc  > 0 else 0.0)
        else:
            domain_w.append((1.0 - bfmc_weight) / n_other if n_other > 0 else 0.0)

    sample_weights = torch.tensor(
        [domain_w[did] for did in dataset.domain_ids], dtype=torch.float
    )

    bfmc_str  = ', '.join(n for n, f in zip(domain_names, is_bfmc) if     f)
    other_str = ', '.join(n for n, f in zip(domain_names, is_bfmc) if not f)
    print(f'  [sampler] BFMC({bfmc_weight*100:.0f}%): {bfmc_str or "없음"}')
    print(f'  [sampler] 기타({(1-bfmc_weight)*100:.0f}%): {other_str or "없음"}')

    return WeightedRandomSampler(sample_weights, len(dataset), replacement=True)


# ── 학습 ─────────────────────────────────────────────────────────────────────
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # ── 모델 로드 ──
    model = BiSeNetV2(n_classes=args.n_classes, aux_mode='train')

    ckpt = torch.load(args.base_model, map_location=device, weights_only=False)
    sd   = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))

    model_sd  = model.state_dict()
    filtered  = {k: v for k, v in sd.items()
                 if k in model_sd and v.shape == model_sd[k].shape}
    skipped   = [k for k in sd if k not in filtered]
    model.load_state_dict(filtered, strict=False)
    print(f'기존 가중치 로드: {args.base_model}')
    print(f'  로드: {len(filtered)}개  스킵(shape 불일치): {len(skipped)}개')
    model.to(device)

    # ── 데이터 ──
    h, w     = args.image_size
    train_ds = LaneDataset(args.train_dir, (h, w), augment=True)

    if args.use_domain_sampler:
        sampler      = make_domain_sampler(train_ds, args.bfmc_val_keywords, args.bfmc_train_weight)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  shuffle=True,  num_workers=4, pin_memory=True, drop_last=True)

    # 도메인별 val DataLoader
    val_loaders = {}   # {domain_name: DataLoader}
    if args.val_dir:
        for d in args.val_dir:
            d_name = _domain_name(d)
            ds     = LaneDataset([d], (h, w), augment=False)
            val_loaders[d_name] = DataLoader(
                ds, batch_size=args.batch_size,
                shuffle=False, num_workers=4, pin_memory=True,
            )

    # ── 옵티마이저: BN/bias는 wd=0, head/aux는 lr*head_lr_mult ──
    wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = 'head' in name or 'aux' in name
        is_nowd = param.ndim == 1
        if   is_head and not is_nowd: lr_mul_wd_params.append(param)
        elif is_head and     is_nowd: lr_mul_nowd_params.append(param)
        elif not is_nowd:             wd_params.append(param)
        else:                         nowd_params.append(param)

    optimizer = optim.AdamW([
        {'params': wd_params,          'lr': args.lr,                      'weight_decay': args.weight_decay},
        {'params': nowd_params,         'lr': args.lr,                      'weight_decay': 0},
        {'params': lr_mul_wd_params,    'lr': args.lr * args.head_lr_mult,  'weight_decay': args.weight_decay},
        {'params': lr_mul_nowd_params,  'lr': args.lr * args.head_lr_mult,  'weight_decay': 0},
    ])

    # ── LR 스케줄러: warmup → cosine ──
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=args.warmup_epochs,
    )
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - args.warmup_epochs),
        eta_min=args.lr * 0.01,
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )

    # ── 손실 함수 ──
    class_weights = np.array(args.class_weights, dtype=np.float32)
    weight_tensor = torch.tensor(class_weights).to(device)
    criterion     = CombinedLoss(weight=weight_tensor, dice_weight=0.3)

    out_dir  = Path(args.output)
    ckpt_dir = out_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_score        = 0.0
    best_domain_mious = {}
    best_path         = ckpt_dir / 'best.pth'
    start_epoch       = 0
    no_improve_count  = 0

    # ── 재개 ──
    if args.resume:
        ckpt_r = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_r['model_state_dict'])
        optimizer.load_state_dict(ckpt_r['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt_r['scheduler_state_dict'])
        start_epoch       = ckpt_r['epoch'] + 1
        best_score        = ckpt_r.get('best_miou', 0.0)
        class_weights     = ckpt_r.get('class_weights', class_weights)
        no_improve_count  = ckpt_r.get('no_improve_count', 0)
        best_domain_mious = ckpt_r.get('per_domain_miou', {})
        print(f'학습 재개: epoch {start_epoch}  best_score={best_score:.4f}')

    print(f'\n학습 시작 (finetune v2): {args.epochs} epochs, batch={args.batch_size}, lr={args.lr}')
    print(f'  warmup={args.warmup_epochs}ep  early_stop patience={args.early_stop_patience}  grad_clip={args.grad_clip}')
    print(f'  head_lr_mult={args.head_lr_mult}  best_metric_mode={args.best_metric_mode}  bfmc_keywords={args.bfmc_val_keywords}')
    sampler_info = f'활성화 (BFMC {args.bfmc_train_weight*100:.0f}%)' if args.use_domain_sampler else '비활성화'
    print(f'  domain_sampler={sampler_info}')
    print(f'  초기 class weights: {class_weights}')

    train_start = time.time()
    epoch_times = []

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        current_lr  = optimizer.param_groups[0]['lr']

        # ── Progressive augmentation ──
        # 0~30%: strength 0.5 / 30~70%: 0.5→1.2 선형 증가 / 70%~: 1.2 고정
        prog = epoch / args.epochs
        if prog < 0.3:
            aug_strength = 0.5
        elif prog < 0.7:
            aug_strength = 0.5 + (prog - 0.3) / 0.4 * 0.7
        else:
            aug_strength = 1.2
        train_ds.strength = aug_strength

        # ── Adaptive dice weight: 0.3 → 0.7 (처음 60% 구간에서 선형 증가) ──
        dice_w = min(0.7, 0.3 + prog / 0.6 * 0.4)
        criterion.update_dice_weight(dice_w)

        # ── Train ──
        model.train()
        model.aux_mode = 'train'
        total_loss = 0.0

        criterion.ce = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32).to(device)
        )

        pbar = tqdm(train_loader,
                    desc=f'Epoch {epoch+1:03d}/{args.epochs}  '
                         f'lr={current_lr:.2e}  aug={aug_strength:.2f}  dice_w={dice_w:.2f}')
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
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / len(train_loader)
        scheduler.step()

        # ── Val: 도메인별 평가 ──
        domain_mious   = {}   # {name: float}
        domain_pc_ious = {}   # {name: np.ndarray}
        domain_sizes   = {}   # {name: int}
        avg_miou       = 0.0
        cur_score      = 0.0

        if val_loaders:
            for d_name, loader in val_loaders.items():
                pc_iou = evaluate(model, loader, device, args.n_classes)
                dm     = float(pc_iou.mean())
                domain_mious[d_name]   = dm
                domain_pc_ious[d_name] = pc_iou
                domain_sizes[d_name]   = len(loader.dataset)
                cls_str = '  '.join(f'cls{c}={pc_iou[c]:.2f}' for c in range(args.n_classes))
                print(f'  [val] {d_name:<32s} mIoU={dm:.3f}  {cls_str}')

            # OVERALL 출력
            avg_miou    = float(np.mean(list(domain_mious.values())))
            bfmc_names  = [k for k in domain_mious if any(kw in k for kw in args.bfmc_val_keywords)]
            other_names = [k for k in domain_mious if k not in bfmc_names]
            bfmc_avg    = float(np.mean([domain_mious[k] for k in bfmc_names]))  if bfmc_names  else 0.0
            other_avg   = float(np.mean([domain_mious[k] for k in other_names])) if other_names else 0.0
            weighted    = bfmc_avg * 0.6 + other_avg * 0.4
            print(f'  [val] {"OVERALL":<32s} mIoU={avg_miou:.3f}  (avg)  weighted={weighted:.3f} (BFMC 60%)')

            # Adaptive class weights: 샘플 수 가중 평균 per_class_iou 사용
            if (epoch + 1) % args.weight_update_interval == 0:
                total_size  = sum(domain_sizes.values())
                avg_pc_iou  = sum(
                    domain_pc_ious[n] * domain_sizes[n] for n in domain_pc_ious
                ) / (total_size + 1e-8)
                class_weights = adapt_weights(class_weights, avg_pc_iou,
                                              alpha=args.weight_adapt_alpha)
                iou_str = '  '.join(f'cls{c}={avg_pc_iou[c]:.3f}' for c in range(args.n_classes))
                w_str   = '  '.join(f'w{c}={class_weights[c]:.2f}' for c in range(args.n_classes))
                print(f'  [weights 업데이트]  {iou_str}')
                print(f'                      {w_str}')

            cur_score = compute_best_score(domain_mious, args.best_metric_mode, args.bfmc_val_keywords)

        # ── 시간 ──
        epoch_elapsed = time.time() - epoch_start
        epoch_times.append(epoch_elapsed)
        eta_sec       = (sum(epoch_times) / len(epoch_times)) * (args.epochs - epoch - 1)
        total_elapsed = time.time() - train_start

        def fmt(sec):
            h2, m, s2 = int(sec//3600), int((sec%3600)//60), int(sec%60)
            return f'{h2:02d}:{m:02d}:{s2:02d}' if h2 > 0 else f'{m:02d}:{s2:02d}'

        print(f'  loss={avg_loss:.4f}  val_mIoU(avg)={avg_miou:.4f}  best_score={cur_score:.4f}'
              f'  | 에폭:{fmt(epoch_elapsed)}  경과:{fmt(total_elapsed)}  남은:{fmt(eta_sec)}')

        # ── Best 저장 ──
        if cur_score > best_score:
            best_score        = cur_score
            best_domain_mious = dict(domain_mious)
            no_improve_count  = 0
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_miou':            best_score,
                'class_weights':        class_weights,
                'no_improve_count':     no_improve_count,
                'per_domain_miou':      best_domain_mious,
                'args':                 vars(args),
            }, best_path)
            print(f'  ✓ best 저장: score={best_score:.4f}  (mode={args.best_metric_mode})')
        else:
            no_improve_count += 1

        # ── Early stopping ──
        if args.early_stop_patience > 0 and no_improve_count >= args.early_stop_patience:
            print(f'\n  Early stopping: {no_improve_count} epochs 동안 개선 없음.')
            break

        if (epoch + 1) % args.save_interval == 0:
            torch.save({
                'epoch':                epoch,
                'model_state_dict':     model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_miou':            best_score,
                'class_weights':        class_weights,
                'no_improve_count':     no_improve_count,
                'per_domain_miou':      domain_mious,
            }, ckpt_dir / f'epoch_{epoch+1:03d}.pth')

    total_time = fmt(time.time() - train_start)
    print(f'\n학습 완료!  총 소요 시간: {total_time}')
    print(f'  best 모델: {best_path}  (score={best_score:.4f}  mode={args.best_metric_mode})')
    if best_domain_mious:
        print('  [best epoch 도메인별 mIoU]')
        for d_name, dm in best_domain_mious.items():
            print(f'    {d_name:<32s} {dm:.4f}')

    # ── ONNX 변환 ──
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
    parser.add_argument('--base_model',              default='./bisenet-0204.pth',
                        help='파인튜닝 시작 가중치 (.pth)')
    parser.add_argument('--train_dir',               nargs='+', default=['./output_3class/train'],
                        help='학습 디렉토리 (여러 개 가능)')
    parser.add_argument('--val_dir',                 nargs='+', default=None,
                        help='검증 디렉토리 (여러 개 가능, 생략 가능)')
    parser.add_argument('--output',                  default='./finetune_output')
    parser.add_argument('--n_classes',               type=int,   default=3)
    parser.add_argument('--epochs',                  type=int,   default=100)
    parser.add_argument('--batch_size',              type=int,   default=8)
    parser.add_argument('--lr',                      type=float, default=1e-3,
                        help='파인튜닝 LR (scratch보다 낮게, head는 lr*head_lr_mult 적용)')
    parser.add_argument('--weight_decay',            type=float, default=5e-4)
    parser.add_argument('--class_weights',           type=float, nargs='+', default=[1.0, 6.0, 6.0])
    parser.add_argument('--image_size',              type=int,   nargs=2,   default=[512, 1024])
    parser.add_argument('--save_interval',           type=int,   default=10)
    parser.add_argument('--resume',                  default=None,
                        help='체크포인트 경로 (이어서 학습할 때 사용)')
    # ── 적응형 파라미터 ──
    parser.add_argument('--warmup_epochs',           type=int,   default=5,
                        help='LR linear warmup 에폭 수 (파인튜닝은 짧게)')
    parser.add_argument('--weight_update_interval',  type=int,   default=10,
                        help='class weights 업데이트 주기 (에폭)')
    parser.add_argument('--weight_adapt_alpha',      type=float, default=0.3,
                        help='class weights EMA 계수 (0=고정, 1=즉시반영)')
    parser.add_argument('--early_stop_patience',     type=int,   default=30,
                        help='early stopping patience (0=비활성화)')
    parser.add_argument('--grad_clip',               type=float, default=1.0,
                        help='gradient clipping max norm (0=비활성화)')
    parser.add_argument('--head_lr_mult',            type=float, default=4.0,
                        help='head/aux 레이어 LR 배수 (backbone 대비, 구버전=10)')
    # ── 도메인별 val ──
    parser.add_argument('--use_domain_sampler',      action='store_true', default=False,
                        help='BFMC 도메인 oversample (WeightedRandomSampler, shuffle 대체)')
    parser.add_argument('--bfmc_train_weight',       type=float, default=0.6,
                        help='BFMC 도메인 샘플 비율 (use_domain_sampler 활성화 시, 기본 0.6)')
    parser.add_argument('--best_metric_mode',        default='weighted',
                        choices=['avg', 'weighted', 'bfmc_only'],
                        help='best 저장 기준: avg=전체평균 / weighted=BFMC60%+기타40% / bfmc_only=BFMC평균')
    parser.add_argument('--bfmc_val_keywords',       nargs='+', default=['bfmc'],
                        help='BFMC 도메인 판별 키워드 (도메인 이름에 포함되면 BFMC로 분류)')
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()
