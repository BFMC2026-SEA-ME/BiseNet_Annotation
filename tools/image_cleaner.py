#!/usr/bin/env python3
"""
Image Cleaner Tool
- Space: next image
- F: delete current image and move to next
- B: previous image
- Split selector: test / train / valid
"""

import os
import json
from pathlib import Path
from flask import Flask, jsonify, request, send_file, render_template_string

DATASET_ROOT = Path(__file__).parent.parent / "dataset_bfmc_v2"
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

app = Flask(__name__)

# In-memory image list per split (rebuilt on request)
_cache: dict[str, list[str]] = {}


def get_images(split: str) -> list[str]:
    if split not in _cache:
        _cache[split] = []
    folder = DATASET_ROOT / split
    imgs = sorted(
        str(p) for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    )
    _cache[split] = imgs
    return imgs


HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<title>Image Cleaner</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #1a1a1a;
    color: #eee;
    font-family: 'Segoe UI', sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  #toolbar {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 16px;
    background: #252525;
    border-bottom: 1px solid #333;
    flex-shrink: 0;
  }
  #toolbar h1 { font-size: 16px; font-weight: 600; color: #aaa; }
  .split-btn {
    padding: 5px 14px;
    border-radius: 4px;
    border: 1px solid #444;
    background: #333;
    color: #ccc;
    cursor: pointer;
    font-size: 13px;
  }
  .split-btn.active { background: #3a7bd5; border-color: #3a7bd5; color: #fff; }
  #info {
    margin-left: auto;
    font-size: 13px;
    color: #888;
    min-width: 220px;
    text-align: right;
  }
  #info span { color: #ccc; }
  #hint {
    font-size: 12px;
    color: #555;
    padding: 4px 16px;
    background: #1e1e1e;
    flex-shrink: 0;
  }
  #hint b { color: #888; }
  #canvas-wrap {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  #img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
    transition: opacity 0.1s;
  }
  #overlay {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    font-size: 72px;
    font-weight: 900;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.15s;
  }
  #overlay.delete { color: #e74c3c; }
  #overlay.next   { color: #2ecc71; }
  #filename {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(0,0,0,0.6);
    color: #ccc;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 4px;
    max-width: 90%;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  #toast {
    position: fixed;
    bottom: 50px;
    left: 50%;
    transform: translateX(-50%);
    background: #e74c3c;
    color: #fff;
    padding: 10px 22px;
    border-radius: 6px;
    font-size: 14px;
    opacity: 0;
    transition: opacity 0.3s;
    pointer-events: none;
    z-index: 100;
  }
  #progress {
    height: 3px;
    background: #333;
    flex-shrink: 0;
  }
  #progress-bar {
    height: 100%;
    background: #3a7bd5;
    transition: width 0.2s;
  }
  #empty {
    display: none;
    font-size: 20px;
    color: #555;
  }
</style>
</head>
<body>
<div id="toolbar">
  <h1>Image Cleaner</h1>
  <button class="split-btn active" data-split="train">train</button>
  <button class="split-btn" data-split="valid">valid</button>
  <button class="split-btn" data-split="test">test</button>
  <div id="info">split: <span id="cur-split">train</span> &nbsp;|&nbsp;
    <span id="cur-idx">0</span> / <span id="total">0</span> &nbsp;|&nbsp;
    삭제됨: <span id="deleted">0</span>
  </div>
</div>
<div id="hint">
  <b>Space</b> 다음 &nbsp;|&nbsp; <b>←</b><b>→</b> 이전/다음 &nbsp;|&nbsp;
  <b>F</b> 삭제 &nbsp;|&nbsp; <b>B</b> 이전
</div>
<div id="progress"><div id="progress-bar"></div></div>
<div id="canvas-wrap">
  <img id="img" src="" alt="">
  <div id="overlay"></div>
  <div id="filename"></div>
  <div id="empty">이 split에 이미지가 없습니다.</div>
</div>
<div id="toast"></div>

<script>
let state = { split: 'train', images: [], idx: 0, deleted: 0 };

async function loadSplit(split) {
  const res = await fetch(`/api/images?split=${split}`);
  const data = await res.json();
  state.split = split;
  state.images = data.images;
  state.idx = 0;
  state.deleted = 0;
  document.getElementById('cur-split').textContent = split;
  document.getElementById('deleted').textContent = 0;
  updateSplitButtons();
  showCurrent();
}

function showCurrent() {
  const imgs = state.images;
  const total = imgs.length;
  document.getElementById('total').textContent = total;

  if (total === 0) {
    document.getElementById('img').style.display = 'none';
    document.getElementById('empty').style.display = 'block';
    document.getElementById('cur-idx').textContent = 0;
    document.getElementById('progress-bar').style.width = '0%';
    document.getElementById('filename').textContent = '';
    return;
  }

  document.getElementById('img').style.display = 'block';
  document.getElementById('empty').style.display = 'none';

  const idx = Math.min(state.idx, total - 1);
  state.idx = idx;
  const path = imgs[idx];
  const filename = path.split('/').pop();
  document.getElementById('cur-idx').textContent = idx + 1;
  document.getElementById('img').src = `/api/image?path=${encodeURIComponent(path)}&t=${Date.now()}`;
  document.getElementById('filename').textContent = filename;
  document.getElementById('progress-bar').style.width = `${((idx + 1) / total) * 100}%`;
}

function nextImage() {
  if (state.images.length === 0) return;
  state.idx = (state.idx + 1) % state.images.length;
  showCurrent();
  flash('next', '▶');
}

function prevImage() {
  if (state.images.length === 0) return;
  state.idx = (state.idx - 1 + state.images.length) % state.images.length;
  showCurrent();
}

async function deleteImage() {
  if (state.images.length === 0) return;
  const path = state.images[state.idx];
  const filename = path.split('/').pop();

  const res = await fetch('/api/delete', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path })
  });
  const data = await res.json();

  if (data.ok) {
    state.images.splice(state.idx, 1);
    state.deleted++;
    document.getElementById('deleted').textContent = state.deleted;
    if (state.idx >= state.images.length) state.idx = state.images.length - 1;
    flash('delete', '🗑');
    showToast(`삭제: ${filename}`);
    showCurrent();
  } else {
    showToast(`오류: ${data.error}`, '#e67e22');
  }
}

function flash(cls, text) {
  const el = document.getElementById('overlay');
  el.className = cls;
  el.textContent = text;
  el.style.opacity = '1';
  setTimeout(() => { el.style.opacity = '0'; }, 300);
}

function showToast(msg, bg = '#e74c3c') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.background = bg;
  el.style.opacity = '1';
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.opacity = '0'; }, 2000);
}

function updateSplitButtons() {
  document.querySelectorAll('.split-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.split === state.split);
  });
}

document.querySelectorAll('.split-btn').forEach(btn => {
  btn.addEventListener('click', () => loadSplit(btn.dataset.split));
});

document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') { e.preventDefault(); nextImage(); }
  else if (e.code === 'KeyF') { e.preventDefault(); deleteImage(); }
  else if (e.code === 'KeyB' || e.code === 'ArrowLeft') { e.preventDefault(); prevImage(); }
  else if (e.code === 'ArrowRight') { e.preventDefault(); nextImage(); }
  else if (e.code === 'Digit1') loadSplit('train');
  else if (e.code === 'Digit2') loadSplit('valid');
  else if (e.code === 'Digit3') loadSplit('test');
});

// init
loadSplit('train');
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/images")
def api_images():
    split = request.args.get("split", "train")
    if split not in SPLITS:
        return jsonify({"error": "invalid split"}), 400
    images = get_images(split)
    return jsonify({"images": images, "count": len(images)})


@app.route("/api/image")
def api_image():
    path = request.args.get("path", "")
    p = Path(path)
    # Security: must be inside DATASET_ROOT
    try:
        p.resolve().relative_to(DATASET_ROOT.resolve())
    except ValueError:
        return jsonify({"error": "forbidden"}), 403
    if not p.exists():
        return jsonify({"error": "not found"}), 404
    return send_file(str(p))


@app.route("/api/delete", methods=["POST"])
def api_delete():
    data = request.get_json()
    path = data.get("path", "")
    p = Path(path)
    try:
        p.resolve().relative_to(DATASET_ROOT.resolve())
    except ValueError:
        return jsonify({"ok": False, "error": "forbidden"}), 403
    if not p.exists():
        return jsonify({"ok": False, "error": "file not found"}), 404
    try:
        p.unlink()
        # Invalidate cache for this split
        split = p.parent.name
        if split in _cache:
            del _cache[split]
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    print(f"Dataset: {DATASET_ROOT}")
    for s in SPLITS:
        n = len(get_images(s))
        print(f"  {s}: {n} images")
    print("→ http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False)
