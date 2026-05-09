#!/usr/bin/env python3
"""
Auto-Label Tablet Tool  (autolabel_tablet.py)
  - 태블릿 펜 전용 어노테이션 툴
  - Pointer Events API (펜 압력 감지, 팜 리젝션)
  - 같은 네트워크 기기에서 브라우저로 접속 가능

사용법:
  python3 autolabel_tablet.py
  python3 autolabel_tablet.py --split train --port 5005
  python3 autolabel_tablet.py --infer-only
"""

import argparse
import base64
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

DATASET_ROOT = Path(__file__).parent / "dataset_bfmc_v2"
CHECKPOINT   = Path(__file__).parent / "best_0508.pth"
N_CLASSES    = 3
IMAGE_SIZE   = (512, 1024)
SPLITS       = ["train", "valid", "test"]
IMG_EXTS     = {".jpg", ".jpeg", ".png"}

CLASS_COLORS = [
    [0,   0,   0,   0  ],
    [0,   230, 0,   160],
    [255, 100, 0,   160],
]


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
        h, w = bgr_img.shape[:2]
        rgb  = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        inp  = cv2.resize(rgb, (IMAGE_SIZE[1], IMAGE_SIZE[0])).astype(np.float32) / 255.0
        inp  = (inp - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        t    = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        with torch.no_grad():
            pred = self.model(t)[0].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        return cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)


def run_inference_all(model, root, splits, overwrite=False):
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
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            mask = model.predict(img)
            cv2.imwrite(str(mask_dir / f"{img_path.stem}.png"), mask)
            total += 1
    print(f"추론 완료: {total}장 새로 생성")


HTML = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
<title>Auto-Label Tablet</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
html, body {
  width: 100%; height: 100%;
  background: #111; color: #eee;
  font-family: 'Segoe UI', sans-serif;
  overflow: hidden; user-select: none;
}

/* ── layout ── */
#app { display: flex; flex-direction: column; height: 100vh; }

/* ── top bar ── */
#topbar {
  display: flex; align-items: center; gap: 8px; flex-shrink: 0;
  padding: 6px 12px; background: #1a1a1a; border-bottom: 1px solid #2a2a2a;
}
#topbar h1 { font-size: 13px; color: #777; white-space: nowrap; }
#prog-wrap { flex: 1; display: flex; flex-direction: column; gap: 2px; padding: 0 8px; }
#prog-bar  { height: 4px; background: #333; border-radius: 2px; overflow: hidden; }
#prog-fill { height: 100%; background: #FF9800; transition: width .3s; }
#prog-text { font-size: 11px; color: #666; }
#filename-top { font-size: 11px; color: #555;
                max-width: 220px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* ── main area ── */
#main { display: flex; flex: 1; overflow: hidden; }

/* ── canvas ── */
#canvas-wrap {
  flex: 1; position: relative; overflow: hidden;
  background: #1a1a1a; touch-action: none;
}
#imgCanvas, #maskCanvas {
  position: absolute; image-rendering: pixelated;
  touch-action: none;
}
#maskCanvas { cursor: crosshair; }

/* ── right panel ── */
#panel {
  width: 180px; flex-shrink: 0;
  background: #1c1c1c; border-left: 1px solid #2a2a2a;
  display: flex; flex-direction: column; padding: 10px 8px; gap: 10px;
  overflow-y: auto;
}
.sec-title { font-size: 10px; color: #555; font-weight: 700;
             text-transform: uppercase; letter-spacing: .06em; margin-bottom: 2px; }

/* class buttons — big for pen */
.cls-btn {
  display: flex; align-items: center; gap: 8px;
  padding: 12px 10px; border-radius: 6px;
  border: 2px solid #333; background: #242424;
  color: #777; cursor: pointer; font-size: 13px; font-weight: 700;
  width: 100%; touch-action: manipulation; transition: all .1s;
}
.cls-dot { width: 12px; height: 12px; border-radius: 50%; flex-shrink: 0; }
.cls-btn[data-cls="0"].active { border-color:#888; background:#1f1f1f; color:#ddd; }
.cls-btn[data-cls="1"].active { border-color:#0c0; background:#0a2a0a; color:#0d0; }
.cls-btn[data-cls="2"].active { border-color:#f70; background:#2a1200; color:#f80; }

/* brush */
#brushSlider { width: 100%; height: 28px; accent-color: #FF9800; cursor: pointer; }
#brush-info  { display: flex; justify-content: space-between; font-size: 11px; color: #666; }

/* pressure toggle */
#pressureToggle {
  display: flex; align-items: center; gap: 6px;
  font-size: 11px; color: #666; cursor: pointer;
  padding: 6px 0; touch-action: manipulation;
}
#pressureToggle input { accent-color: #FF9800; width: 14px; height: 14px; }

/* palm rejection */
#palmToggle {
  display: flex; align-items: center; gap: 6px;
  font-size: 11px; color: #666; cursor: pointer;
  padding: 6px 0; touch-action: manipulation;
}
#palmToggle input { accent-color: #FF9800; width: 14px; height: 14px; }

hr { border-color: #2a2a2a; }

/* nav buttons — big touch targets */
.nav-btn {
  padding: 13px 0; border-radius: 6px; border: none;
  cursor: pointer; font-size: 13px; font-weight: 700;
  width: 100%; touch-action: manipulation; transition: background .1s;
}
.btn-save  { background: #FF9800; color: #111; }
.btn-save:active  { background: #cc6600; }
.btn-prev  { background: #2d2d2d; color: #aaa; }
.btn-prev:active  { background: #3a3a3a; }
.btn-skip  { background: #222; color: #666; }
.btn-skip:active  { background: #2d2d2d; }
.btn-undo  { background: #1d2a3a; color: #7af; }
.btn-undo:active  { background: #253545; }
.btn-reset { background: #2a1414; color: #f88; }
.btn-reset:active { background: #3a1a1a; }

/* saved badge */
#saved-badge {
  text-align: center; font-size: 11px; color: #555; padding: 2px 0;
}

/* pen type indicator */
#pen-indicator {
  text-align: center; font-size: 11px; padding: 4px 6px;
  border-radius: 4px; background: #222;
}

/* toast */
#toast {
  position: fixed; bottom: 20px; left: 50%; transform: translateX(-50%);
  background: #333; color: #fff; padding: 8px 18px; border-radius: 6px;
  font-size: 13px; opacity: 0; pointer-events: none;
  transition: opacity .25s; z-index: 99;
}
</style>
</head>
<body>
<div id="app">

  <!-- top bar -->
  <div id="topbar">
    <h1>Tablet Labeler</h1>
    <div id="prog-wrap">
      <div id="prog-bar"><div id="prog-fill" style="width:0%"></div></div>
      <div id="prog-text"><span id="cur-idx">0</span>/<span id="total">0</span>
        &nbsp;·&nbsp; <span id="split-label">-</span>
        &nbsp;·&nbsp; 저장: <span id="saved-count">0</span>
      </div>
    </div>
    <span id="filename-top">-</span>
  </div>

  <div id="main">

    <!-- canvas -->
    <div id="canvas-wrap">
      <canvas id="imgCanvas"></canvas>
      <canvas id="maskCanvas"></canvas>
    </div>

    <!-- right panel -->
    <div id="panel">

      <div>
        <div class="sec-title">클래스</div>
        <button class="cls-btn active" data-cls="0" onclick="setClass(0)">
          <span class="cls-dot" style="background:#888"></span>배경 지우기
        </button>
        <div style="height:4px"></div>
        <button class="cls-btn" data-cls="1" onclick="setClass(1)">
          <span class="cls-dot" style="background:#0d0"></span>차선
        </button>
        <div style="height:4px"></div>
        <button class="cls-btn" data-cls="2" onclick="setClass(2)">
          <span class="cls-dot" style="background:#f80"></span>교차로
        </button>
      </div>

      <hr>

      <div>
        <div class="sec-title">브러시  <span id="brushVal" style="color:#FF9800">20</span>px</div>
        <input id="brushSlider" type="range" min="2" max="100" value="20"
               oninput="brushR=+this.value; document.getElementById('brushVal').textContent=brushR">
        <div id="brush-info"><span>2</span><span>100</span></div>
        <label id="pressureToggle">
          <input type="checkbox" id="pressureCheck" checked>
          펜 압력 → 브러시 크기
        </label>
        <label id="palmToggle">
          <input type="checkbox" id="palmCheck" checked>
          팜 리젝션 (펜만)
        </label>
      </div>

      <hr>

      <div>
        <div class="sec-title">이동</div>
        <button class="nav-btn btn-save"  onclick="saveAndNext()">저장 + 다음 ▶</button>
        <div style="height:4px"></div>
        <button class="nav-btn btn-prev"  onclick="prevImage()">◀ 이전</button>
        <div style="height:4px"></div>
        <button class="nav-btn btn-undo"  onclick="undo()">↩ 실행취소</button>
        <div style="height:4px"></div>
        <button class="nav-btn btn-skip"  onclick="skipImage()">스킵</button>
        <div style="height:4px"></div>
        <button class="nav-btn btn-reset" onclick="resetMask()">추론 리셋</button>
      </div>

      <hr>

      <div id="pen-indicator" style="color:#666;">펜 대기중...</div>
      <div id="saved-badge">저장 완료: <span id="saved-count2">0</span>장</div>

    </div>
  </div>
</div>
<div id="toast"></div>

<script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
<script>
// ── elements ────────────────────────────────────────────
const imgCanvas  = document.getElementById('imgCanvas');
const maskCanvas = document.getElementById('maskCanvas');
const imgCtx     = imgCanvas.getContext('2d');
const maskCtx    = maskCanvas.getContext('2d');
const wrap       = document.getElementById('canvas-wrap');

// ── state ───────────────────────────────────────────────
let socket;
let imgW = 0, imgH = 0;
let maskData = null, origMask = null, currentImg = null;
let brushR = 20, curClass = 0, painting = false, lastPt = null;

const UNDO_LIMIT = 30;
let undoStack = [];

const CLS_COLORS = [
  [0,   0,   0,   0  ],
  [0,   230, 0,   160],
  [255, 100, 0,   160],
];

// ── socket ──────────────────────────────────────────────
window.onload = function() {
  socket = io();
  socket.on('connect',    () => socket.emit('request_image'));
  socket.on('image_data', onImageData);
  socket.on('saved',      d  => showToast('저장: ' + d.filename, '#293'));
  socket.on('complete',   () => showToast('모든 이미지 완료!', '#269'));

  // pointer events (펜 + 터치 + 마우스 통합)
  maskCanvas.addEventListener('pointerdown',  onPointerDown,  { passive: false });
  maskCanvas.addEventListener('pointermove',  onPointerMove,  { passive: false });
  maskCanvas.addEventListener('pointerup',    onPointerUp);
  maskCanvas.addEventListener('pointercancel',onPointerUp);
  maskCanvas.addEventListener('pointerleave', onPointerUp);

  // 캔버스에서 스크롤/확대 방지
  maskCanvas.addEventListener('touchstart', e => e.preventDefault(), { passive: false });
  maskCanvas.addEventListener('touchmove',  e => e.preventDefault(), { passive: false });

  // 키보드 (PC에서도 사용 가능)
  document.addEventListener('keydown', onKey);
  window.addEventListener('resize', onResize);
};

// ── image load ──────────────────────────────────────────
function onImageData(data) {
  imgW = data.width; imgH = data.height;
  const raw = atob(data.mask);
  maskData  = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) maskData[i] = raw.charCodeAt(i);
  origMask  = maskData.slice();
  undoStack = [];

  const img = new Image();
  img.onload = () => { currentImg = img; onResize(); };
  img.src = 'data:image/jpeg;base64,' + data.image;

  const pct = (data.current / data.total * 100).toFixed(1) + '%';
  document.getElementById('cur-idx').textContent      = data.current;
  document.getElementById('total').textContent         = data.total;
  document.getElementById('split-label').textContent  = data.split;
  document.getElementById('saved-count').textContent  = data.saved_count;
  document.getElementById('saved-count2').textContent = data.saved_count;
  document.getElementById('filename-top').textContent = data.filename;
  document.getElementById('prog-fill').style.width    = pct;
}

// ── canvas sizing ────────────────────────────────────────
function onResize() {
  if (!currentImg) return;
  const cw = wrap.clientWidth, ch = wrap.clientHeight;
  [imgCanvas, maskCanvas].forEach(c => {
    c.width = cw; c.height = ch;
    c.style.left = '0px'; c.style.top = '0px';
  });
  drawImage(); drawMask();
}

function drawImage() {
  if (!currentImg) return;
  imgCtx.drawImage(currentImg, 0, 0, imgCanvas.width, imgCanvas.height);
}

function drawMask() {
  if (!maskData) return;
  const cw = maskCanvas.width, ch = maskCanvas.height;
  const id = maskCtx.createImageData(cw, ch);
  const d  = id.data;
  const sx = imgW / cw, sy = imgH / ch;
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const cls = maskData[Math.min(Math.round(y*sy), imgH-1) * imgW
                         + Math.min(Math.round(x*sx), imgW-1)];
      const c = CLS_COLORS[cls] || CLS_COLORS[0];
      const i = (y * cw + x) * 4;
      d[i]=c[0]; d[i+1]=c[1]; d[i+2]=c[2]; d[i+3]=c[3];
    }
  }
  maskCtx.putImageData(id, 0, 0);
}

// ── pointer coords ───────────────────────────────────────
function ptrToCanvas(e) {
  const rect = maskCanvas.getBoundingClientRect();
  const cw = maskCanvas.width, ch = maskCanvas.height;
  const px = (e.clientX - rect.left) * (cw / rect.width);
  const py = (e.clientY - rect.top)  * (ch / rect.height);
  return {
    px, py,
    mx: Math.round(px * imgW / cw),
    my: Math.round(py * imgH / ch),
  };
}

// ── brush drawing ────────────────────────────────────────
function effectiveBrush(pressure) {
  if (!document.getElementById('pressureCheck').checked || pressure <= 0)
    return brushR;
  // 압력 0.1~1.0 → 브러시 크기 30%~100%
  const p = Math.max(0.1, Math.min(1.0, pressure));
  return Math.max(2, Math.round(brushR * (0.3 + 0.7 * p)));
}

function paintAt(mx, my, px, py, r) {
  const cw = maskCanvas.width;
  const scX = imgW / cw;
  const mr  = Math.max(1, Math.round(r * scX));
  const mr2 = mr * mr;
  const x0 = Math.max(0, mx-mr), x1 = Math.min(imgW-1, mx+mr);
  const y0 = Math.max(0, my-mr), y1 = Math.min(imgH-1, my+mr);
  for (let y = y0; y <= y1; y++)
    for (let x = x0; x <= x1; x++)
      if ((x-mx)*(x-mx)+(y-my)*(y-my) <= mr2)
        maskData[y*imgW+x] = curClass;

  // 직접 canvas에 원 그리기
  maskCtx.save();
  maskCtx.beginPath();
  maskCtx.arc(px, py, r, 0, Math.PI*2);
  if (curClass === 0) {
    maskCtx.clip();
    maskCtx.globalCompositeOperation = 'destination-out';
    maskCtx.fillStyle = 'rgba(0,0,0,1)';
  } else {
    maskCtx.clip();
    maskCtx.globalCompositeOperation = 'destination-out';
    maskCtx.fillStyle = 'rgba(0,0,0,1)';
    maskCtx.fill();
    maskCtx.beginPath();
    maskCtx.arc(px, py, r, 0, Math.PI*2);
    const col = CLS_COLORS[curClass];
    maskCtx.globalCompositeOperation = 'source-over';
    maskCtx.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${(col[3]/255).toFixed(3)})`;
  }
  maskCtx.fill();
  maskCtx.restore();
}

function paintLine(p0, p1, r0, r1) {
  const dist  = Math.hypot(p1.mx-p0.mx, p1.my-p0.my);
  const steps = Math.max(1, Math.ceil(dist));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    paintAt(
      Math.round(p0.mx + (p1.mx-p0.mx)*t),
      Math.round(p0.my + (p1.my-p0.my)*t),
      p0.px + (p1.px-p0.px)*t,
      p0.py + (p1.py-p0.py)*t,
      r0 + (r1-r0)*t,
    );
  }
}

// ── pointer handlers ─────────────────────────────────────
function isPalmRejected(e) {
  if (!document.getElementById('palmCheck').checked) return false;
  return e.pointerType === 'touch';  // 터치(손가락)는 무시, 펜/마우스만 허용
}

function onPointerDown(e) {
  if (isPalmRejected(e)) return;
  e.preventDefault();
  maskCanvas.setPointerCapture(e.pointerId);
  painting = true;

  // undo 스냅샷
  undoStack.push(maskData.slice());
  if (undoStack.length > UNDO_LIMIT) undoStack.shift();

  const pt = ptrToCanvas(e);
  const r  = effectiveBrush(e.pressure);
  paintAt(pt.mx, pt.my, pt.px, pt.py, r);
  lastPt = { ...pt, r };

  updatePenIndicator(e);
}

function onPointerMove(e) {
  if (!painting || isPalmRejected(e)) return;
  e.preventDefault();
  const pt = ptrToCanvas(e);
  const r  = effectiveBrush(e.pressure);
  if (lastPt) paintLine(lastPt, pt, lastPt.r, r);
  else        paintAt(pt.mx, pt.my, pt.px, pt.py, r);
  lastPt = { ...pt, r };

  updatePenIndicator(e);
}

function onPointerUp(e) {
  painting = false; lastPt = null;
}

function updatePenIndicator(e) {
  const el = document.getElementById('pen-indicator');
  const typeMap = { pen: '🖊 펜', touch: '👆 손가락', mouse: '🖱 마우스' };
  const label = typeMap[e.pointerType] || e.pointerType;
  const pres  = e.pressure > 0 ? ` | 압력 ${(e.pressure*100).toFixed(0)}%` : '';
  el.textContent = label + pres;
  el.style.color = e.pointerType === 'pen' ? '#FF9800' : '#666';
}

// ── controls ─────────────────────────────────────────────
function setClass(c) {
  curClass = c;
  document.querySelectorAll('.cls-btn').forEach(b =>
    b.classList.toggle('active', +b.dataset.cls === c));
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
function prevImage()  { socket.emit('prev_image'); }
function skipImage()  { socket.emit('skip_image'); }
function resetMask()  { maskData.set(origMask); undoStack = []; drawMask(); showToast('추론 결과로 리셋'); }
function undo() {
  if (!undoStack.length) { showToast('되돌릴 내용 없음'); return; }
  maskData.set(undoStack.pop()); drawMask(); showToast('실행 취소');
}

// ── keyboard (PC 겸용) ────────────────────────────────────
function onKey(e) {
  if (e.target.tagName === 'INPUT') return;
  if (e.ctrlKey && (e.key==='z'||e.key==='Z')) { e.preventDefault(); undo(); return; }
  if      (e.key==='f'||e.key==='F'||e.key==='ArrowRight') { e.preventDefault(); saveAndNext(); }
  else if (e.key==='ArrowLeft')  { e.preventDefault(); prevImage(); }
  else if (e.key==='s'||e.key==='S') skipImage();
  else if (e.key==='r'||e.key==='R') resetMask();
  else if (e.key==='1') setClass(0);
  else if (e.key==='2') setClass(1);
  else if (e.key==='3') setClass(2);
  else if (e.key==='='||e.key==='+') {
    brushR = Math.min(100, brushR+3);
    document.getElementById('brushSlider').value = brushR;
    document.getElementById('brushVal').textContent = brushR;
  } else if (e.key==='-') {
    brushR = Math.max(2, brushR-3);
    document.getElementById('brushSlider').value = brushR;
    document.getElementById('brushVal').textContent = brushR;
  }
}

// ── toast ─────────────────────────────────────────────────
function showToast(msg, bg='#333') {
  const t = document.getElementById('toast');
  t.textContent=msg; t.style.background=bg; t.style.opacity='1';
  clearTimeout(t._t);
  t._t = setTimeout(()=>t.style.opacity='0', 2200);
}
</script>
</body>
</html>
"""


class TabletServer:
    def __init__(self, root, splits, model, port=5005):
        self.root, self.port, self.model = root, port, model
        self.samples = []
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
        self.app.config["SECRET_KEY"] = "tablet-label"
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        self._setup()

    def _first_unsaved(self):
        for i, (p, md, _) in enumerate(self.samples):
            if not (md / f"{p.stem}.png").exists():
                return i
        return 0

    def _saved_count(self):
        return sum(1 for p, md, _ in self.samples if (md / f"{p.stem}.png").exists())

    def _get_data(self):
        if not (0 <= self.idx < len(self.samples)):
            return None
        img_path, mask_dir, sp = self.samples[self.idx]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        mask_path = mask_dir / f"{img_path.stem}.png"
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (h, w):
                mask = self.model.predict(bgr)
        else:
            print(f"  추론: {img_path.name}")
            mask = self.model.predict(bgr)
        _, buf  = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return {
            "image":       base64.b64encode(buf).decode(),
            "mask":        base64.b64encode(mask.astype(np.uint8).tobytes()).decode(),
            "width": w, "height": h,
            "filename":    img_path.name,
            "split":       sp,
            "current":     self.idx + 1,
            "total":       len(self.samples),
            "saved_count": self._saved_count(),
        }

    def _save_mask(self, mask_b64, w, h):
        img_path, mask_dir, _ = self.samples[self.idx]
        raw  = base64.b64decode(mask_b64)
        mask = np.frombuffer(raw, dtype=np.uint8).reshape(h, w)
        out  = mask_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(out), mask)
        print(f"  저장: {out.relative_to(self.root)}")
        return img_path.name

    def _setup(self):
        @self.app.route("/")
        def index(): return render_template_string(HTML)

        @self.socketio.on("request_image")
        def on_req():
            d = self._get_data()
            if d: self.socketio.emit("image_data", d)

        @self.socketio.on("save_mask")
        def on_save(data):
            fname = self._save_mask(data["mask"], data["width"], data["height"])
            self.socketio.emit("saved", {"filename": fname})

        @self.socketio.on("next_image")
        def on_next():
            self.idx += 1
            if self.idx >= len(self.samples):
                self.socketio.emit("complete", {}); self.idx = len(self.samples)-1
            else:
                d = self._get_data()
                if d: self.socketio.emit("image_data", d)

        @self.socketio.on("prev_image")
        def on_prev():
            self.idx = max(0, self.idx-1)
            d = self._get_data()
            if d: self.socketio.emit("image_data", d)

        @self.socketio.on("skip_image")
        def on_skip():
            self.idx += 1
            if self.idx >= len(self.samples):
                self.socketio.emit("complete", {}); self.idx = len(self.samples)-1
            else:
                d = self._get_data()
                if d: self.socketio.emit("image_data", d)

    def run(self):
        import socket as _sock
        try: ip = _sock.gethostbyname(_sock.gethostname())
        except: ip = "127.0.0.1"
        print(f"\n{'='*55}")
        print(" Auto-Label  Tablet Edition")
        print(f"{'='*55}")
        print(f"  PC:     http://localhost:{self.port}")
        print(f"  태블릿: http://{ip}:{self.port}")
        print(f"{'='*55}\n")
        self.socketio.run(self.app, host="0.0.0.0", port=self.port,
                          debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",      default="all")
    parser.add_argument("--port",       type=int, default=5005)
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    parser.add_argument("--infer-only", action="store_true")
    parser.add_argument("--overwrite",  action="store_true")
    a = parser.parse_args()

    splits = SPLITS if a.split == "all" else [a.split]
    model  = Model(Path(a.checkpoint))

    if a.infer_only:
        run_inference_all(model, DATASET_ROOT, splits, overwrite=a.overwrite)
    else:
        TabletServer(DATASET_ROOT, splits, model, port=a.port).run()
