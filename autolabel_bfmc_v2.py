#!/usr/bin/env python3
"""
Auto-labeling tool for dataset_bfmc_v2
  1. 시작 시 전체 이미지 자동 추론 (또는 --infer-only 로 미리 생성)
  2. 웹에서 마스크 확인 + 브러시로 수정
  3. 수정된 마스크를 dataset_bfmc_v2/{split}/masks/ 에 저장

사용법:
  python3 autolabel_bfmc_v2.py                  # 전체 split
  python3 autolabel_bfmc_v2.py --split train     # train 만
  python3 autolabel_bfmc_v2.py --infer-only      # 추론만 (웹 없이)
  python3 autolabel_bfmc_v2.py --port 5004
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, render_template_string
from flask_socketio import SocketIO
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model.bisenetv2 import BiSeNetV2

# ── 설정 ─────────────────────────────────────────────────
DATASET_ROOT = Path(__file__).parent / "dataset_bfmc_v2"
CHECKPOINT   = Path(__file__).parent / "best_0508.pth"
N_CLASSES    = 3
IMAGE_SIZE   = (512, 1024)   # 모델 입력 (H, W)
SPLITS       = ["train", "valid", "test"]
IMG_EXTS     = {".jpg", ".jpeg", ".png"}

# 클래스 색상  [R, G, B, A]  (A=0 → 투명)
CLASS_COLORS = [
    [0,   0,   0,   0  ],   # 0: background (투명)
    [0,   230, 0,   160],   # 1: lane (초록)
    [255, 100, 0,   160],   # 2: intersection (주황)
]
# ─────────────────────────────────────────────────────────


# ── 모델 ─────────────────────────────────────────────────
class Model:
    def __init__(self, checkpoint=CHECKPOINT, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        ckpt  = torch.load(str(checkpoint), map_location=self.device, weights_only=False)
        model = BiSeNetV2(n_classes=N_CLASSES, aux_mode="eval")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.to(self.device).eval()
        self.model = model
        print(f"모델 로드: {checkpoint.name}  device={device}")

    def predict(self, bgr_img) -> np.ndarray:
        """bgr_img → grayscale mask (H, W) uint8, values 0/1/2"""
        h, w = bgr_img.shape[:2]
        rgb  = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        inp  = cv2.resize(rgb, (IMAGE_SIZE[1], IMAGE_SIZE[0])).astype(np.float32) / 255.0
        inp  = (inp - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        t    = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            pred = self.model(t)[0].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        return cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)


# ── 추론 배치 실행 ────────────────────────────────────────
def run_inference_all(model: Model, root: Path, splits: list[str], overwrite=False):
    """모든 이미지에 대해 추론 → masks/ 폴더에 PNG 저장"""
    total = 0
    for sp in splits:
        img_dir  = root / sp
        mask_dir = root / sp / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not imgs:
            continue
        pending = [p for p in imgs if overwrite or not (mask_dir / f"{p.stem}.png").exists()]
        if not pending:
            print(f"  [{sp}] 전부 완료됨 ({len(imgs)}장)")
            continue
        print(f"  [{sp}] 추론 중 ({len(pending)}/{len(imgs)}장)...")
        for img_path in tqdm(pending, desc=sp):
            img  = cv2.imread(str(img_path))
            if img is None:
                continue
            mask = model.predict(img)
            cv2.imwrite(str(mask_dir / f"{img_path.stem}.png"), mask)
            total += 1
    print(f"추론 완료: {total}장 새로 생성")


# ── HTML ─────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>Auto-Label Reviewer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #111; color: #eee; font-family: 'Segoe UI', sans-serif;
       height: 100vh; display: flex; flex-direction: column; overflow: hidden; }

/* ── top bar ── */
#topbar {
  display: flex; align-items: center; gap: 10px;
  padding: 6px 14px; background: #1a1a1a;
  border-bottom: 1px solid #2a2a2a; flex-shrink: 0;
}
#topbar h1 { font-size: 13px; color: #888; }
#prog-bar { height: 3px; background: #222; flex-shrink: 0; }
#prog-fill { height: 100%; background: #FF9800; transition: width .3s; }

/* ── main row ── */
#main { display: flex; flex: 1; overflow: hidden; }

/* ── canvas area ── */
#canvas-wrap {
  flex: 1; position: relative; overflow: hidden; background: #1a1a1a;
}
#imgCanvas, #maskCanvas {
  position: absolute; image-rendering: pixelated;
}
#maskCanvas { cursor: crosshair; }
#cursor-circle {
  position: absolute; border-radius: 50%;
  border: 1.5px solid rgba(255,255,255,0.75);
  pointer-events: none; display: none;
  transform: translate(-50%, -50%);
}

/* ── sidebar ── */
#sidebar {
  width: 230px; flex-shrink: 0;
  background: #1e1e1e; border-left: 1px solid #2a2a2a;
  display: flex; flex-direction: column; overflow-y: auto; padding: 12px;
  gap: 14px;
}
.sb-section { display: flex; flex-direction: column; gap: 6px; }
.sb-title { font-size: 10px; font-weight: 700; color: #555;
            text-transform: uppercase; letter-spacing: .08em; }

/* info rows */
.info-row { display: flex; justify-content: space-between; font-size: 12px; }
.info-row .lbl { color: #666; }
.info-row .val { color: #ccc; font-weight: 600; }
#filename-sb { font-size: 10px; color: #555; word-break: break-all; line-height: 1.4; }
#prog-mini { height: 4px; background: #2a2a2a; border-radius: 2px; overflow: hidden; }
#prog-mini-fill { height: 100%; background: #FF9800; transition: width .3s; }

/* class buttons */
.cls-btn {
  padding: 7px 0; border-radius: 4px; border: 2px solid #333;
  background: #252525; color: #777; cursor: pointer; font-size: 12px;
  font-weight: 700; width: 100%; transition: all .12s; text-align: center;
}
.cls-btn[data-cls="0"].active { background:#1a1a1a; border-color:#888; color:#ddd; }
.cls-btn[data-cls="1"].active { background:#0a300a; border-color:#0c0; color:#0d0; }
.cls-btn[data-cls="2"].active { background:#311800; border-color:#f70; color:#f80; }

/* brush */
#brushSlider { width: 100%; accent-color: #FF9800; }
.brush-row { display: flex; justify-content: space-between; font-size: 11px; color: #666; }

/* nav buttons */
.nav-btn {
  padding: 9px 0; border-radius: 4px; border: none;
  cursor: pointer; font-size: 12px; font-weight: 700;
  width: 100%; transition: background .12s;
}
.btn-save  { background: #FF9800; color: #111; }
.btn-save:hover  { background: #e68000; }
.btn-prev  { background: #333; color: #aaa; }
.btn-prev:hover  { background: #3d3d3d; }
.btn-skip  { background: #282828; color: #777; }
.btn-skip:hover  { background: #333; }
.btn-reset { background: #3a1414; color: #f88; }
.btn-reset:hover { background: #4a1a1a; }

/* shortcuts table */
.sc-row { display: flex; justify-content: space-between;
          font-size: 11px; padding: 2px 0; }
.sc-key { background: #2a2a2a; color: #aaa; padding: 1px 6px;
          border-radius: 3px; font-family: monospace; font-size: 11px; }
.sc-desc { color: #555; }

/* toast */
#toast {
  position: fixed; bottom: 24px; left: 50%; transform: translateX(-50%);
  background: #333; color: #fff; padding: 7px 16px; border-radius: 5px;
  font-size: 12px; opacity: 0; pointer-events: none; transition: opacity .25s; z-index: 99;
}
</style>
</head>
<body>

<div id="topbar">
  <h1>Auto-Label Reviewer</h1>
  <span style="font-size:11px;color:#555;margin-left:8px;" id="filename-top">-</span>
</div>
<div id="prog-bar"><div id="prog-fill" style="width:0%"></div></div>

<div id="main">

  <!-- 캔버스 -->
  <div id="canvas-wrap">
    <canvas id="imgCanvas"></canvas>
    <canvas id="maskCanvas"></canvas>
    <div id="cursor-circle"></div>
  </div>

  <!-- 사이드바 -->
  <div id="sidebar">

    <!-- 진행 상황 -->
    <div class="sb-section">
      <div class="sb-title">Progress</div>
      <div class="info-row">
        <span class="lbl">이미지</span>
        <span class="val"><span id="cur-idx">0</span> / <span id="total">0</span></span>
      </div>
      <div class="info-row">
        <span class="lbl">Split</span>
        <span class="val" id="split-label">-</span>
      </div>
      <div class="info-row">
        <span class="lbl">저장 완료</span>
        <span class="val" id="saved-count">0</span>
      </div>
      <div id="prog-mini"><div id="prog-mini-fill" style="width:0%"></div></div>
      <div id="filename-sb">-</div>
    </div>

    <hr style="border-color:#2a2a2a;">

    <!-- 클래스 선택 -->
    <div class="sb-section">
      <div class="sb-title">Class  <span style="color:#444;font-weight:400;">(단축키 1/2/3)</span></div>
      <button class="cls-btn active" data-cls="0" onclick="setClass(0)">1 — 배경 지우기</button>
      <button class="cls-btn"        data-cls="1" onclick="setClass(1)">2 — 차선</button>
      <button class="cls-btn"        data-cls="2" onclick="setClass(2)">3 — 교차로</button>
    </div>

    <hr style="border-color:#2a2a2a;">

    <!-- 브러시 -->
    <div class="sb-section">
      <div class="sb-title">브러시 크기  <span style="color:#FF9800;" id="brushVal">12</span>px</div>
      <input id="brushSlider" type="range" min="2" max="80" value="12"
             oninput="brushR=+this.value; document.getElementById('brushVal').textContent=brushR">
      <div class="brush-row"><span>2</span><span>휠로도 조절 가능</span><span>80</span></div>
    </div>

    <hr style="border-color:#2a2a2a;">

    <!-- 네비게이션 -->
    <div class="sb-section">
      <div class="sb-title">Navigation</div>
      <button class="nav-btn btn-save"  onclick="saveAndNext()">저장 + 다음  (F / →)</button>
      <button class="nav-btn btn-prev"  onclick="prevImage()">◀ 이전  (←)</button>
      <button class="nav-btn btn-skip"  onclick="skipImage()">스킵  (S)</button>
      <button class="nav-btn btn-reset" onclick="resetMask()">추론 결과로 리셋  (R)</button>
    </div>

    <hr style="border-color:#2a2a2a;">

    <!-- 단축키 -->
    <div class="sb-section">
      <div class="sb-title">단축키</div>
      <div class="sc-row"><span class="sc-key">드래그</span><span class="sc-desc">연속 페인트</span></div>
      <div class="sc-row"><span class="sc-key">1</span><span class="sc-desc">배경 지우기</span></div>
      <div class="sc-row"><span class="sc-key">2</span><span class="sc-desc">차선</span></div>
      <div class="sc-row"><span class="sc-key">3</span><span class="sc-desc">교차로</span></div>
      <div class="sc-row"><span class="sc-key">Ctrl+Z</span><span class="sc-desc">실행 취소</span></div>
      <div class="sc-row"><span class="sc-key">± / 휠</span><span class="sc-desc">브러시 크기</span></div>
      <div class="sc-row"><span class="sc-key">F / →</span><span class="sc-desc">저장+다음</span></div>
      <div class="sc-row"><span class="sc-key">←</span><span class="sc-desc">이전</span></div>
      <div class="sc-row"><span class="sc-key">S</span><span class="sc-desc">스킵</span></div>
      <div class="sc-row"><span class="sc-key">R</span><span class="sc-desc">리셋</span></div>
    </div>

  </div><!-- /sidebar -->
</div><!-- /main -->

<div id="toast"></div>

<script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
<script>
// ── state ──────────────────────────────────────────────
const imgCanvas  = document.getElementById('imgCanvas');
const maskCanvas = document.getElementById('maskCanvas');
const imgCtx     = imgCanvas.getContext('2d');
const maskCtx    = maskCanvas.getContext('2d');
const wrap       = document.getElementById('canvas-wrap');
const cursor     = document.getElementById('cursor-circle');

let socket;
let imgW = 0, imgH = 0;   // original image resolution
let maskData   = null;    // Uint8Array (imgH * imgW), values 0/1/2
let origMask   = null;    // copy of model prediction for reset
let currentImg = null;    // HTMLImageElement
let imageInfo  = null;

let brushR   = 12;
let curClass = 0;
let painting = false;
let lastPt   = null;

const UNDO_LIMIT = 30;
let undoStack = [];  // Uint8Array 스냅샷 배열

function pushUndo() {
  undoStack.push(maskData.slice());
  if (undoStack.length > UNDO_LIMIT) undoStack.shift();
}
function undo() {
  if (undoStack.length === 0) { showToast('되돌릴 내용 없음'); return; }
  maskData.set(undoStack.pop());
  drawMask();
  showToast('실행 취소');
}

// Class colors [R, G, B, A]
const CLS_COLORS = [
  [0,   0,   0,   0  ],
  [0,   230, 0,   160],
  [255, 100, 0,   160],
];

// ── socket ─────────────────────────────────────────────
window.onload = function() {
  socket = io();
  socket.on('connect',    () => socket.emit('request_image'));
  socket.on('image_data', onImageData);
  socket.on('saved',      (d) => showToast('저장 완료: ' + d.filename, '#2a2'));
  socket.on('complete',   () => showToast('모든 이미지 완료!', '#39c'));

  maskCanvas.addEventListener('mousedown',  onMouseDown);
  maskCanvas.addEventListener('mousemove',  onMouseMove);
  maskCanvas.addEventListener('mouseup',    () => { painting = false; lastPt = null; });
  maskCanvas.addEventListener('mouseleave', () => { painting = false; lastPt = null;
                                                     cursor.style.display = 'none'; });
  maskCanvas.addEventListener('wheel', onWheel, { passive: false });

  document.addEventListener('keydown', onKey);
  window.addEventListener('resize', onResize);
};

function onImageData(data) {
  imageInfo = data;
  imgW = data.width;
  imgH = data.height;

  // decode mask: base64 raw bytes → Uint8Array
  const raw = atob(data.mask);
  maskData  = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) maskData[i] = raw.charCodeAt(i);
  origMask  = maskData.slice();

  // decode image
  const img = new Image();
  img.onload = function() {
    currentImg = img;
    onResize();
  };
  img.src = 'data:image/jpeg;base64,' + data.image;

  // UI
  const pct = (data.current / data.total * 100).toFixed(1) + '%';
  document.getElementById('cur-idx').textContent      = data.current;
  document.getElementById('total').textContent         = data.total;
  document.getElementById('split-label').textContent  = data.split;
  document.getElementById('saved-count').textContent  = data.saved_count;
  document.getElementById('filename-top').textContent = data.filename;
  document.getElementById('filename-sb').textContent  = data.filename;
  document.getElementById('prog-fill').style.width    = pct;
  document.getElementById('prog-mini-fill').style.width = pct;
}

// ── canvas sizing ───────────────────────────────────────
function onResize() {
  if (!currentImg) return;
  const cw = wrap.clientWidth;
  const ch = wrap.clientHeight;

  [imgCanvas, maskCanvas].forEach(c => {
    c.width  = cw; c.height = ch;
    c.style.left = '0px';
    c.style.top  = '0px';
  });

  drawImage();
  drawMask();
}

function drawImage() {
  if (!currentImg) return;
  imgCtx.drawImage(currentImg, 0, 0, imgCanvas.width, imgCanvas.height);
}

function drawMask() {
  if (!maskData) return;
  const cw = maskCanvas.width, ch = maskCanvas.height;
  const imageData = maskCtx.createImageData(cw, ch);
  const d = imageData.data;
  const scX = imgW / cw, scY = imgH / ch;

  for (let cy = 0; cy < ch; cy++) {
    for (let cx = 0; cx < cw; cx++) {
      const mx  = Math.min(Math.round(cx * scX), imgW - 1);
      const my  = Math.min(Math.round(cy * scY), imgH - 1);
      const cls = maskData[my * imgW + mx];
      const col = CLS_COLORS[cls] || CLS_COLORS[0];
      const i   = (cy * cw + cx) * 4;
      d[i] = col[0]; d[i+1] = col[1]; d[i+2] = col[2]; d[i+3] = col[3];
    }
  }
  maskCtx.putImageData(imageData, 0, 0);
}

// ── brush ───────────────────────────────────────────────
function canvasToImg(clientX, clientY) {
  const rect = maskCanvas.getBoundingClientRect();
  const cw = maskCanvas.width, ch = maskCanvas.height;
  const scX = imgW / cw, scY = imgH / ch;
  const px = (clientX - rect.left) * (cw / rect.width);
  const py = (clientY - rect.top)  * (ch / rect.height);
  return { px, py, mx: Math.round(px * scX), my: Math.round(py * scY) };
}

// 캔버스에 직접 원 그리기 (drawMask 전체 재호출 없이 빠른 피드백)
function drawCircleOnCanvas(px, py) {
  maskCtx.save();
  maskCtx.beginPath();
  maskCtx.arc(px, py, brushR, 0, Math.PI * 2);
  if (curClass === 0) {
    // 배경: 해당 영역 지우기
    maskCtx.globalCompositeOperation = 'destination-out';
    maskCtx.fillStyle = 'rgba(0,0,0,1)';
  } else {
    // 먼저 이전 색 지우고 새 색 채우기 (겹침 방지)
    maskCtx.clip();
    maskCtx.globalCompositeOperation = 'destination-out';
    maskCtx.fillStyle = 'rgba(0,0,0,1)';
    maskCtx.fill();
    maskCtx.beginPath();
    maskCtx.arc(px, py, brushR, 0, Math.PI * 2);
    maskCtx.globalCompositeOperation = 'source-over';
    const col = CLS_COLORS[curClass];
    maskCtx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${(col[3]/255).toFixed(3)})`;
  }
  maskCtx.fill();
  maskCtx.restore();
}

function paintAt(mx, my, px, py) {
  const cw = maskCanvas.width;
  const scX = imgW / cw;
  const mr  = Math.max(1, Math.round(brushR * scX));
  const mr2 = mr * mr;

  // maskData 업데이트 (원형 영역)
  const x0 = Math.max(0, mx - mr), x1 = Math.min(imgW - 1, mx + mr);
  const y0 = Math.max(0, my - mr), y1 = Math.min(imgH - 1, my + mr);
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if ((x-mx)*(x-mx)+(y-my)*(y-my) <= mr2) maskData[y*imgW+x] = curClass;
    }
  }

  // 캔버스에 직접 그리기 (전체 재렌더 없음 → 빠름)
  drawCircleOnCanvas(px, py);
}

function paintLine(p0, p1) {
  const dist  = Math.hypot(p1.mx - p0.mx, p1.my - p0.my);
  const steps = Math.max(1, Math.ceil(dist));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    paintAt(
      Math.round(p0.mx + (p1.mx - p0.mx) * t),
      Math.round(p0.my + (p1.my - p0.my) * t),
      p0.px + (p1.px - p0.px) * t,
      p0.py + (p1.py - p0.py) * t,
    );
  }
}

function onMouseDown(e) {
  if (e.button !== 0) return;
  painting = true;
  pushUndo();  // 스트로크 시작 전 스냅샷
  const pt = canvasToImg(e.clientX, e.clientY);
  paintAt(pt.mx, pt.my, pt.px, pt.py);
  lastPt = pt;
}

function onMouseMove(e) {
  // 커서 원: canvas-wrap 기준 절대좌표
  const wrapRect = wrap.getBoundingClientRect();
  cursor.style.display = 'block';
  cursor.style.left   = (e.clientX - wrapRect.left) + 'px';
  cursor.style.top    = (e.clientY - wrapRect.top)  + 'px';
  cursor.style.width  = (brushR * 2) + 'px';
  cursor.style.height = (brushR * 2) + 'px';

  if (!painting) return;
  const pt = canvasToImg(e.clientX, e.clientY);
  if (lastPt) paintLine(lastPt, pt);
  else        paintAt(pt.mx, pt.my, pt.px, pt.py);
  lastPt = pt;
}

function onWheel(e) {
  e.preventDefault();
  brushR = Math.max(2, Math.min(60, brushR + (e.deltaY < 0 ? 2 : -2)));
  document.getElementById('brushSlider').value = brushR;
  document.getElementById('brushVal').textContent = brushR;
}

// ── controls ────────────────────────────────────────────
function setClass(c) {
  curClass = c;
  document.querySelectorAll('.cls-btn').forEach(b => {
    b.classList.toggle('active', +b.dataset.cls === c);
  });
}

function encodeMask() {
  let s = '';
  maskData.forEach(v => s += String.fromCharCode(v));
  return btoa(s);
}

function saveAndNext() {
  socket.emit('save_mask', { mask: encodeMask(), width: imgW, height: imgH });
  socket.emit('next_image');
}
function prevImage() { socket.emit('prev_image'); }
function skipImage() { socket.emit('skip_image'); }
function resetMask() { maskData.set(origMask); drawMask(); showToast('추론 결과로 리셋'); }

function onKey(e) {
  if (e.target.tagName === 'INPUT') return;
  if (e.ctrlKey && (e.key === 'z' || e.key === 'Z')) { e.preventDefault(); undo(); return; }
  if      (e.key === 'f' || e.key === 'F' || e.key === 'ArrowRight') { e.preventDefault(); saveAndNext(); }
  else if (e.key === 'ArrowLeft')                                     { e.preventDefault(); prevImage(); }
  else if (e.key === 's' || e.key === 'S')                           skipImage();
  else if (e.key === 'r' || e.key === 'R')                           resetMask();
  else if (e.key === '1')                                             setClass(0);
  else if (e.key === '2')                                             setClass(1);
  else if (e.key === '3')                                             setClass(2);
  else if (e.key === '=' || e.key === '+') {
    brushR = Math.min(60, brushR + 2);
    document.getElementById('brushSlider').value = brushR;
    document.getElementById('brushVal').textContent = brushR;
  } else if (e.key === '-') {
    brushR = Math.max(2, brushR - 2);
    document.getElementById('brushSlider').value = brushR;
    document.getElementById('brushVal').textContent = brushR;
  }
}

// ── toast ────────────────────────────────────────────────
function showToast(msg, bg = '#333') {
  const t = document.getElementById('toast');
  t.textContent = msg; t.style.background = bg; t.style.opacity = '1';
  clearTimeout(t._tid);
  t._tid = setTimeout(() => t.style.opacity = '0', 2000);
}
</script>
</body>
</html>
"""


# ── Flask 앱 ──────────────────────────────────────────────
class AutoLabelServer:
    def __init__(self, root: Path, splits: list[str], model: Model, port=5004):
        self.root   = root
        self.port   = port
        self.model  = model

        # 전체 샘플 수집: (img_path, mask_dir, split)
        self.samples: list[tuple[Path, Path, str]] = []
        for sp in splits:
            img_dir  = root / sp
            mask_dir = root / sp / "masks"
            mask_dir.mkdir(parents=True, exist_ok=True)
            imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
            for p in imgs:
                self.samples.append((p, mask_dir, sp))

        if not self.samples:
            raise ValueError("이미지 없음")

        self.idx = self._first_unsaved()
        print(f"총 {len(self.samples)}장  |  시작 idx={self.idx+1}")

        self.app      = Flask(__name__)
        self.app.config["SECRET_KEY"] = "autolabel"
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        self._setup()

    def _first_unsaved(self) -> int:
        for i, (img_path, mask_dir, _) in enumerate(self.samples):
            if not (mask_dir / f"{img_path.stem}.png").exists():
                return i
        return 0

    def _saved_count(self) -> int:
        return sum(
            1 for img_path, mask_dir, _ in self.samples
            if (mask_dir / f"{img_path.stem}.png").exists()
        )

    def _get_data(self):
        if not (0 <= self.idx < len(self.samples)):
            return None
        img_path, mask_dir, sp = self.samples[self.idx]

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return None
        h, w = bgr.shape[:2]

        # 저장된 마스크 있으면 로드, 없으면 추론
        mask_path = mask_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (h, w):
                mask = self.model.predict(bgr)
        else:
            print(f"  추론: {img_path.name}")
            mask = self.model.predict(bgr)

        # 인코딩
        _, buf   = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        img_b64  = base64.b64encode(buf).decode()
        mask_b64 = base64.b64encode(mask.astype(np.uint8).tobytes()).decode()

        return {
            "image":       img_b64,
            "mask":        mask_b64,
            "width":       w,
            "height":      h,
            "filename":    img_path.name,
            "split":       sp,
            "current":     self.idx + 1,
            "total":       len(self.samples),
            "saved_count": self._saved_count(),
        }

    def _save_mask(self, mask_b64: str, w: int, h: int):
        img_path, mask_dir, _ = self.samples[self.idx]
        raw  = base64.b64decode(mask_b64)
        mask = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)
        out  = mask_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(out), mask)
        print(f"  저장: {out.relative_to(self.root)}  classes={np.unique(mask).tolist()}")
        return img_path.name

    def _setup(self):
        @self.app.route("/")
        def index():
            return render_template_string(HTML)

        @self.socketio.on("request_image")
        def on_req():
            d = self._get_data()
            if d:
                self.socketio.emit("image_data", d)

        @self.socketio.on("save_mask")
        def on_save(data):
            fname = self._save_mask(data["mask"], data["width"], data["height"])
            self.socketio.emit("saved", {"filename": fname})

        @self.socketio.on("next_image")
        def on_next():
            self.idx += 1
            if self.idx >= len(self.samples):
                self.socketio.emit("complete", {})
                self.idx = len(self.samples) - 1
            else:
                d = self._get_data()
                if d:
                    self.socketio.emit("image_data", d)

        @self.socketio.on("prev_image")
        def on_prev():
            self.idx = max(0, self.idx - 1)
            d = self._get_data()
            if d:
                self.socketio.emit("image_data", d)

        @self.socketio.on("skip_image")
        def on_skip():
            self.idx += 1
            if self.idx >= len(self.samples):
                self.socketio.emit("complete", {})
                self.idx = len(self.samples) - 1
            else:
                d = self._get_data()
                if d:
                    self.socketio.emit("image_data", d)

    def run(self):
        import socket as _sock
        try:
            ip = _sock.gethostbyname(_sock.gethostname())
        except Exception:
            ip = "127.0.0.1"
        print(f"\n{'='*55}")
        print(" Auto-Label Reviewer  |  BFMC v2")
        print(f"{'='*55}")
        print(f"  http://localhost:{self.port}")
        print(f"  http://{ip}:{self.port}")
        print(f"{'='*55}\n")
        self.socketio.run(self.app, host="0.0.0.0", port=self.port,
                          debug=False, allow_unsafe_werkzeug=True)


# ── main ─────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",      default="all",
                        help="train / valid / test / all  (기본: all)")
    parser.add_argument("--port",       type=int, default=5004)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--infer-only", action="store_true",
                        help="추론만 실행하고 웹 서버 시작 안 함")
    parser.add_argument("--overwrite",  action="store_true",
                        help="이미 있는 마스크도 재추론")
    a = parser.parse_args()

    splits = SPLITS if a.split == "all" else [a.split]

    model = Model(Path(a.checkpoint))

    if a.infer_only:
        run_inference_all(model, DATASET_ROOT, splits, overwrite=a.overwrite)
    else:
        # 미리 추론 안 된 것만 배치 추론 후 서버 시작
        # (저장된 마스크 없는 이미지는 on-demand 추론)
        AutoLabelServer(DATASET_ROOT, splits, model, port=a.port).run()
