#!/usr/bin/env python3
"""
dataset_bfmc_v2 전용 Web-based annotation tool

dataset_bfmc_v2/{train,valid,test}/ 이미지에 어노테이션하고
dataset_bfmc_v2/{train,valid,test}/annotations/ 에 JSON으로 저장합니다.

클래스:
  1 - 차선 (line)           → 열린 폴리라인
  2 - 교차로 (intersection)  → 폴리라인

사용법:
  python3 annotate_lanes_web_bfmc_v2.py
  python3 annotate_lanes_web_bfmc_v2.py --split train --port 5003
  python3 annotate_lanes_web_bfmc_v2.py --split all   --start 50
"""

import json
import base64
from pathlib import Path
from flask import Flask, render_template_string
from flask_socketio import SocketIO
import cv2

DATASET_ROOT = Path(__file__).parent / "dataset_bfmc_v2"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>BFMC v2 Annotation Tool</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #1a1a1a;
            color: #fff;
            overflow: hidden;
        }
        .container { display: flex; height: 100vh; }
        .main-area { flex: 1; display: flex; flex-direction: column; padding: 20px; }
        .sidebar { width: 300px; background-color: #2a2a2a; padding: 20px; overflow-y: auto; }
        h1 { color: #FF9800; margin-bottom: 10px; }
        .canvas-container {
            flex: 1;
            background-color: #000;
            border: 2px solid #FF9800;
            border-radius: 8px;
            position: relative;
            overflow: hidden;
            cursor: crosshair;
        }
        #canvas { position: absolute; top: 0; left: 0; }
        .controls { margin-top: 15px; display: flex; gap: 10px; flex-wrap: wrap; }
        button {
            padding: 10px 20px; border: none; border-radius: 5px;
            cursor: pointer; font-size: 14px; font-weight: bold; transition: all 0.2s;
        }
        .btn-primary  { background-color: #FF9800; color: #111; }
        .btn-primary:hover  { background-color: #e68900; }
        .btn-secondary { background-color: #555; color: white; }
        .btn-secondary:hover { background-color: #666; }
        .btn-danger { background-color: #f44336; color: white; }
        .btn-danger:hover { background-color: #da190b; }
        .btn-class {
            padding: 10px 20px; border: 2px solid #555; border-radius: 5px;
            cursor: pointer; font-size: 14px; font-weight: bold;
            background-color: #333; color: #aaa; transition: all 0.2s;
        }
        .btn-class.active-lane  { background-color: #2d6a2d; border-color: #4CAF50; color: #4CAF50; }
        .btn-class.active-inter { background-color: #5a3d00; border-color: #FF9800; color: #FF9800; }
        .info-box { background-color: #333; padding: 15px; border-radius: 8px; margin-bottom: 15px; }
        .info-item {
            display: flex; justify-content: space-between;
            margin: 8px 0; padding: 5px 0; border-bottom: 1px solid #444;
        }
        .info-label { color: #888; }
        .info-value { color: #FF9800; font-weight: bold; }
        .lane-list { margin-top: 15px; }
        .lane-item {
            background-color: #333; padding: 10px; margin: 5px 0;
            border-radius: 5px; display: flex; justify-content: space-between;
            align-items: center; cursor: move; transition: all 0.2s;
        }
        .lane-item:hover   { background-color: #3a3a3a; }
        .lane-item.dragging  { opacity: 0.5; cursor: grabbing; }
        .lane-item.drag-over { border-top: 3px solid #FF9800; }
        .lane-info { display: flex; align-items: center; }
        .lane-color { width: 20px; height: 20px; border-radius: 3px; display: inline-block; margin-right: 10px; }
        .lane-actions { display: flex; gap: 5px; }
        .help-section { margin-top: 20px; padding-top: 20px; border-top: 2px solid #444; }
        .help-section h3 { color: #FF9800; margin-bottom: 10px; }
        .shortcut { display: flex; justify-content: space-between; padding: 5px 0; font-size: 13px; }
        .key { background-color: #555; padding: 2px 8px; border-radius: 3px; font-family: monospace; }
        .progress-bar { width: 100%; height: 20px; background-color: #333; border-radius: 10px; overflow: hidden; margin-top: 10px; }
        .progress-fill { height: 100%; background-color: #FF9800; transition: width 0.3s; }
        .drag-handle { cursor: grab; padding: 5px; margin-right: 5px; color: #888; }
        .split-badge {
            display: inline-block; padding: 2px 8px; border-radius: 3px;
            font-size: 11px; font-weight: bold; margin-left: 6px;
        }
        .split-train { background: #1a3a5c; color: #5bc0ff; }
        .split-valid { background: #1a4a1a; color: #5bff5b; }
        .split-test  { background: #4a1a1a; color: #ff5b5b; }
    </style>
    <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
</head>
<body>
<div class="container">
    <div class="main-area">
        <h1>BFMC v2 Annotation Tool
            <span id="splitBadge" class="split-badge split-train">train</span>
        </h1>
        <div class="canvas-container" id="canvasContainer">
            <canvas id="canvas"></canvas>
        </div>
        <div class="controls">
            <div style="display:flex; gap:10px; align-items:center; margin-bottom:8px; width:100%;">
                <span style="color:#888; font-size:14px; font-weight:bold;">Class:</span>
                <button id="btnClass1" class="btn-class active-lane"  onclick="setClass(1)">1 - 차선 (Lane)</button>
                <button id="btnClass2" class="btn-class"              onclick="setClass(2)">2 - 교차로 (Intersection)</button>
            </div>
            <button class="btn-primary"   onclick="finishShape()">Finish (Space)</button>
            <button class="btn-secondary" onclick="undoPoint()">Undo (U)</button>
            <button class="btn-secondary" onclick="resetImage()">Reset (R)</button>
            <button class="btn-primary"   onclick="nextImage()">Next (F/→)</button>
            <button class="btn-secondary" onclick="prevImage()">Previous (←)</button>
            <button class="btn-danger"    onclick="skipImage()">Skip (S)</button>
        </div>
    </div>

    <div class="sidebar">
        <div class="info-box">
            <h3>Jump to Frame</h3>
            <div style="display:flex; gap:8px;">
                <input id="jumpInput" type="number" min="1" placeholder="Frame #"
                    style="flex:1; padding:8px; background:#444; border:1px solid #666;
                           border-radius:4px; color:#fff; font-size:14px;"
                    onkeydown="if(event.key==='Enter') jumpToFrame()">
                <button onclick="jumpToFrame()"
                    style="padding:8px 14px; background:#FF9800; border:none;
                           border-radius:4px; color:#111; font-weight:bold; cursor:pointer;">Go</button>
            </div>
        </div>

        <div class="info-box">
            <h3>Progress</h3>
            <div class="info-item">
                <span class="info-label">Image:</span>
                <span class="info-value" id="imageNum">0/0</span>
            </div>
            <div class="info-item">
                <span class="info-label">Split:</span>
                <span class="info-value" id="splitLabel">-</span>
            </div>
            <div class="info-item">
                <span class="info-label">Filename:</span>
                <span class="info-value" id="imageName" style="font-size:11px; word-break:break-all;">-</span>
            </div>
            <div class="progress-bar">
                <div class="progress-fill" id="progressBar" style="width:0%"></div>
            </div>
            <div class="info-item">
                <span class="info-label">Status:</span>
                <span class="info-value" id="annotationStatus">New</span>
            </div>
            <div class="info-item">
                <span class="info-label">Annotated:</span>
                <span class="info-value" id="annotatedCount">0</span>
            </div>
            <div class="info-item">
                <span class="info-label">Current Shape:</span>
                <span class="info-value" id="currentShape">Shape 1</span>
            </div>
            <div class="info-item">
                <span class="info-label">Class:</span>
                <span class="info-value" id="currentClassLabel" style="color:#4CAF50;">1 - 차선</span>
            </div>
            <div class="info-item">
                <span class="info-label">Points:</span>
                <span class="info-value" id="pointCount">0</span>
            </div>
            <div class="info-item">
                <span class="info-label">Saved Shapes:</span>
                <span class="info-value" id="shapeCount">0</span>
            </div>
        </div>

        <div class="lane-list" id="shapeList">
            <h3>Shapes (Drag to Reorder)</h3>
        </div>

        <div class="help-section">
            <h3>Keyboard Shortcuts</h3>
            <div class="shortcut"><span>Click</span><span class="key">Add point</span></div>
            <div class="shortcut"><span>Space</span><span class="key">Finish shape</span></div>
            <div class="shortcut"><span>F / →</span><span class="key">Save & Next</span></div>
            <div class="shortcut"><span>←</span><span class="key">Prev image</span></div>
            <div class="shortcut"><span>U</span><span class="key">Undo point</span></div>
            <div class="shortcut"><span>R</span><span class="key">Reset image</span></div>
            <div class="shortcut"><span>S</span><span class="key">Skip (no save)</span></div>
            <div class="shortcut"><span>1 / 2</span><span class="key">Switch class</span></div>
        </div>
    </div>
</div>

<script>
    const canvas    = document.getElementById('canvas');
    const ctx       = canvas.getContext('2d');
    const container = document.getElementById('canvasContainer');

    let socket;
    let currentImage    = null;
    let currentPts      = [];
    let completedShapes = [];
    let imageData       = null;
    let draggedIdx      = null;
    let currentClass    = 1;

    const laneColors  = ['#00FF00', '#44FF44', '#88FF88', '#00CC00', '#00FF88'];
    const interColors = ['#FF9800', '#FFBB33', '#FFA000', '#FF6D00', '#FFCC00'];

    function setClass(n) {
        currentClass = n;
        document.getElementById('btnClass1').className = 'btn-class' + (n === 1 ? ' active-lane' : '');
        document.getElementById('btnClass2').className = 'btn-class' + (n === 2 ? ' active-inter' : '');
        const el = document.getElementById('currentClassLabel');
        if (n === 1) { el.textContent = '1 - 차선';   el.style.color = '#4CAF50'; }
        else         { el.textContent = '2 - 교차로';  el.style.color = '#FF9800'; }
    }

    window.onload = function() {
        socket = io.connect('http://' + document.domain + ':' + location.port);
        socket.on('connect', () => socket.emit('request_image'));

        socket.on('image_data', function(data) {
            imageData       = data;
            completedShapes = (data.existing_annotations && data.existing_annotations.length > 0)
                              ? data.existing_annotations : [];
            currentPts = [];
            loadImage(data);
            updateInfo();
            updateShapeList();

            const badge = document.getElementById('splitBadge');
            badge.textContent = data.split;
            badge.className = 'split-badge split-' + data.split;
        });

        socket.on('annotation_saved', function() {});

        socket.on('complete', function() {
            alert('모든 이미지 어노테이션 완료!');
        });

        canvas.addEventListener('click', function(e) {
            const rect = canvas.getBoundingClientRect();
            const x = (e.clientX - rect.left) * (canvas.width  / rect.width);
            const y = (e.clientY - rect.top)  * (canvas.height / rect.height);
            const sx = imageData.width  / canvas.width;
            const sy = imageData.height / canvas.height;
            currentPts.push([Math.round(x * sx), Math.round(y * sy)]);
            updateInfo();
            redraw();
        });

        document.addEventListener('keydown', function(e) {
            if (e.target.tagName === 'INPUT') return;
            if      (e.key === ' ')                                              { e.preventDefault(); finishShape(); }
            else if (e.key === 'f' || e.key === 'F' || e.key === 'ArrowRight')  { e.preventDefault(); nextImage(); }
            else if (e.key === 'ArrowLeft')                                      { e.preventDefault(); prevImage(); }
            else if (e.key === 'u' || e.key === 'U')                             undoPoint();
            else if (e.key === 'r' || e.key === 'R')                             resetImage();
            else if (e.key === 's' || e.key === 'S')                             skipImage();
            else if (e.key === '1')                                              setClass(1);
            else if (e.key === '2')                                              setClass(2);
        });

        resizeCanvas();
        window.addEventListener('resize', resizeCanvas);
    };

    function resizeCanvas() {
        const rect = container.getBoundingClientRect();
        canvas.width  = rect.width;
        canvas.height = rect.height;
        redraw();
    }

    function loadImage(data) {
        const img = new Image();
        img.onload = function() { currentImage = img; resizeCanvas(); };
        img.src = 'data:image/jpeg;base64,' + data.image;
    }

    function finishShape() {
        if (currentPts.length < 2) { alert('최소 2개 점 필요'); return; }
        completedShapes.push({ class: currentClass, points: [...currentPts] });
        currentPts = [];
        updateInfo();
        updateShapeList();
        redraw();
    }

    function undoPoint() {
        if (currentPts.length > 0) {
            currentPts.pop();
        } else if (completedShapes.length > 0) {
            const last = completedShapes.pop();
            currentPts = last.points;
            setClass(last.class);
            updateShapeList();
        }
        updateInfo();
        redraw();
    }

    function resetImage() {
        if (completedShapes.length > 0 && !confirm('모든 shape를 초기화할까요?')) return;
        currentPts = []; completedShapes = [];
        updateInfo(); updateShapeList(); redraw();
    }

    function nextImage() {
        if (currentPts.length > 0 && !confirm('미완성 shape가 있습니다. 계속할까요?')) return;
        socket.emit('save_annotation', { annotations: completedShapes });
        socket.emit('next_image');
    }
    function prevImage() { socket.emit('prev_image'); }
    function skipImage() { socket.emit('skip_image'); }

    function redraw() {
        if (!currentImage) return;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(currentImage, 0, 0, canvas.width, canvas.height);

        const sx = canvas.width  / imageData.width;
        const sy = canvas.height / imageData.height;

        completedShapes.forEach((shape, idx) => {
            const palette = shape.class === 2 ? interColors : laneColors;
            drawShape(shape.points, palette[idx % palette.length], sx, sy, false);
        });

        if (currentPts.length > 0) {
            const color = currentClass === 2 ? '#FFCC00' : '#00FF00';
            drawShape(currentPts, color, sx, sy, true);
        }
    }

    function drawShape(points, color, sx, sy, isActive) {
        if (!points.length) return;
        ctx.strokeStyle = color;
        ctx.lineWidth   = isActive ? 3 : 2;

        ctx.beginPath();
        points.forEach((pt, i) => {
            const x = pt[0] * sx, y = pt[1] * sy;
            i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        });
        ctx.stroke();

        points.forEach(pt => {
            const r = isActive ? 4 : 3;
            ctx.fillStyle = color;
            ctx.fillRect(pt[0]*sx - r, pt[1]*sy - r, r*2, r*2);
        });
    }

    function updateInfo() {
        if (!imageData) return;
        document.getElementById('imageNum').textContent   = imageData.current + '/' + imageData.total;
        document.getElementById('imageName').textContent  = imageData.filename || '-';
        document.getElementById('splitLabel').textContent = imageData.split    || '-';
        document.getElementById('annotatedCount').textContent = imageData.annotated_count || 0;
        document.getElementById('progressBar').style.width =
            (imageData.current / imageData.total * 100).toFixed(1) + '%';

        const statusEl = document.getElementById('annotationStatus');
        if (completedShapes.length > 0) {
            statusEl.textContent = 'Editing'; statusEl.style.color = '#FF9800';
        } else if (imageData.existing_annotations && imageData.existing_annotations.length > 0) {
            statusEl.textContent = 'Editing'; statusEl.style.color = '#FF9800';
        } else {
            statusEl.textContent = 'New';     statusEl.style.color = '#4CAF50';
        }
        document.getElementById('currentShape').textContent = 'Shape ' + (completedShapes.length + 1);
        document.getElementById('pointCount').textContent   = currentPts.length;
        document.getElementById('shapeCount').textContent   = completedShapes.length;
    }

    function updateShapeList() {
        const list = document.getElementById('shapeList');
        list.innerHTML = '<h3>Shapes (Drag to Reorder)</h3>';

        completedShapes.forEach((shape, idx) => {
            const div   = document.createElement('div');
            div.className  = 'lane-item';
            div.draggable  = true;
            div.dataset.index = idx;
            const color = shape.class === 2 ? '#FF9800' : '#4CAF50';
            const label = shape.class === 2 ? '[교차로]' : '[차선]';

            div.innerHTML = `
                <div class="lane-info">
                    <span class="drag-handle">☰</span>
                    <span class="lane-color" style="background-color:${color}"></span>
                    ${label} ${idx+1} (${shape.points.length}pts)
                </div>
                <div class="lane-actions">
                    <button onclick="deleteShape(${idx})"
                        style="padding:5px 10px; background:#f44336; border:none;
                               border-radius:3px; color:white; cursor:pointer;">Del</button>
                </div>`;

            div.addEventListener('dragstart',  handleDragStart);
            div.addEventListener('dragend',    handleDragEnd);
            div.addEventListener('dragover',   handleDragOver);
            div.addEventListener('drop',       handleDrop);
            div.addEventListener('dragleave',  handleDragLeave);
            list.appendChild(div);
        });
    }

    function handleDragStart(e) {
        draggedIdx = parseInt(e.target.dataset.index);
        e.target.classList.add('dragging');
        e.dataTransfer.effectAllowed = 'move';
    }
    function handleDragEnd(e) {
        e.target.classList.remove('dragging');
        document.querySelectorAll('.lane-item').forEach(i => i.classList.remove('drag-over'));
    }
    function handleDragOver(e) {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'move';
        const t = e.target.closest('.lane-item');
        if (t) t.classList.add('drag-over');
        return false;
    }
    function handleDragLeave(e) {
        const t = e.target.closest('.lane-item');
        if (t) t.classList.remove('drag-over');
    }
    function handleDrop(e) {
        e.stopPropagation();
        const t = e.target.closest('.lane-item');
        if (!t || draggedIdx === null) return false;
        const dropIdx = parseInt(t.dataset.index);
        if (draggedIdx !== dropIdx) {
            const item = completedShapes.splice(draggedIdx, 1)[0];
            completedShapes.splice(dropIdx, 0, item);
            updateInfo(); updateShapeList(); redraw();
        }
        return false;
    }

    function deleteShape(idx) {
        if (confirm('Shape ' + (idx+1) + ' 삭제?')) {
            completedShapes.splice(idx, 1);
            updateInfo(); updateShapeList(); redraw();
        }
    }

    function jumpToFrame() {
        const val = parseInt(document.getElementById('jumpInput').value);
        if (isNaN(val) || val < 1) return;
        socket.emit('jump_to_frame', { index: val - 1 });
        document.getElementById('jumpInput').value = '';
    }
</script>
</body>
</html>
"""


class BFMCv2Annotator:
    def __init__(self, data_root=None, split='all', port=5003, start_frame=None):
        self.port = port
        root = Path(data_root) if data_root else DATASET_ROOT

        splits = ['train', 'valid', 'test'] if split == 'all' else [split]

        self.samples = []  # (img_path, ann_dir, split_name)
        for sp in splits:
            img_dir = root / sp
            ann_dir = root / sp / 'annotations'
            ann_dir.mkdir(parents=True, exist_ok=True)
            if not img_dir.exists():
                print(f'  [{sp}] 폴더 없음, 스킵')
                continue
            imgs = sorted(p for p in img_dir.iterdir()
                          if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
            for img_path in imgs:
                self.samples.append((img_path, ann_dir, sp))
            print(f'  [{sp}] {len(imgs)}장')

        if not self.samples:
            raise ValueError(f'이미지 없음: {root}')

        print(f'총 {len(self.samples)}장')

        self.current_idx = 0
        if start_frame is not None:
            self.current_idx = max(0, min(start_frame - 1, len(self.samples) - 1))
        else:
            self._resume()

        self.app      = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'bfmc-v2-annotator'
        self.socketio = SocketIO(self.app, cors_allowed_origins='*')
        self._setup_routes()

    def _resume(self):
        for idx, (img_path, ann_dir, _) in enumerate(self.samples):
            if not (ann_dir / f'{img_path.stem}.json').exists():
                self.current_idx = idx
                print(f'  첫 미어노테이션: {idx+1}번 ({img_path.name})')
                return
        print('  모든 이미지 완료 — 처음부터 검토합니다.')
        self.current_idx = 0

    def _annotated_count(self):
        return sum(
            1 for img_path, ann_dir, _ in self.samples
            if (ann_dir / f'{img_path.stem}.json').exists()
        )

    def get_image_data(self):
        if self.current_idx >= len(self.samples):
            return None
        img_path, ann_dir, split_name = self.samples[self.current_idx]
        img = cv2.imread(str(img_path))
        if img is None:
            return None

        _, buf = cv2.imencode('.jpg', img)
        img_b64 = base64.b64encode(buf).decode('utf-8')

        ann_path = ann_dir / f'{img_path.stem}.json'
        existing = []
        if ann_path.exists():
            try:
                with open(ann_path) as f:
                    existing = json.load(f).get('annotations', [])
            except Exception as e:
                print(f'  로드 오류: {e}')

        return {
            'image':                img_b64,
            'filename':             img_path.name,
            'split':                split_name,
            'width':                img.shape[1],
            'height':               img.shape[0],
            'current':              self.current_idx + 1,
            'total':                len(self.samples),
            'annotated_count':      self._annotated_count(),
            'existing_annotations': existing,
        }

    def save_annotation(self, annotations):
        img_path, ann_dir, _ = self.samples[self.current_idx]
        img = cv2.imread(str(img_path))
        ann_path = ann_dir / f'{img_path.stem}.json'
        with open(ann_path, 'w', encoding='utf-8') as f:
            json.dump({
                'image':       img_path.name,
                'width':       img.shape[1],
                'height':      img.shape[0],
                'annotations': annotations,
            }, f, ensure_ascii=False, indent=2)
        n1 = sum(1 for a in annotations if a.get('class') == 1)
        n2 = sum(1 for a in annotations if a.get('class') == 2)
        print(f'  저장: {ann_path.name}  (차선:{n1} 교차로:{n2})')

    def _setup_routes(self):
        @self.app.route('/')
        def index():
            return render_template_string(HTML_TEMPLATE)

        @self.socketio.on('connect')
        def on_connect():
            print('클라이언트 연결')

        @self.socketio.on('request_image')
        def on_request():
            data = self.get_image_data()
            if data:
                self.socketio.emit('image_data', data)

        @self.socketio.on('save_annotation')
        def on_save(data):
            anns = data.get('annotations', [])
            self.save_annotation(anns)
            self.socketio.emit('annotation_saved', {})

        @self.socketio.on('next_image')
        def on_next():
            self.current_idx += 1
            if self.current_idx >= len(self.samples):
                self.socketio.emit('complete', {})
                print('✓ 모든 이미지 완료!')
            else:
                data = self.get_image_data()
                if data:
                    self.socketio.emit('image_data', data)

        @self.socketio.on('prev_image')
        def on_prev():
            if self.current_idx > 0:
                self.current_idx -= 1
            data = self.get_image_data()
            if data:
                self.socketio.emit('image_data', data)

        @self.socketio.on('skip_image')
        def on_skip():
            print(f'  스킵: {self.samples[self.current_idx][0].name}')
            self.current_idx += 1
            if self.current_idx >= len(self.samples):
                self.socketio.emit('complete', {})
            else:
                data = self.get_image_data()
                if data:
                    self.socketio.emit('image_data', data)

        @self.socketio.on('jump_to_frame')
        def on_jump(data):
            idx = max(0, min(int(data.get('index', 0)), len(self.samples) - 1))
            self.current_idx = idx
            print(f'  점프 → {idx+1}: {self.samples[idx][0].name}')
            img_data = self.get_image_data()
            if img_data:
                self.socketio.emit('image_data', img_data)

    def run(self):
        import socket as _sock
        try:
            ip = _sock.gethostbyname(_sock.gethostname())
        except Exception:
            ip = '127.0.0.1'

        print('\n' + '='*60)
        print('BFMC v2 Annotation Tool')
        print('='*60)
        print(f'  이미지:    {len(self.samples)}장')
        print(f'  시작:      {self.current_idx + 1}번')
        print(f'  Local:    http://localhost:{self.port}')
        print(f'  Network:  http://{ip}:{self.port}')
        print('='*60 + '\n')

        try:
            self.socketio.run(self.app, host='0.0.0.0', port=self.port,
                              debug=False, allow_unsafe_werkzeug=True)
        except KeyboardInterrupt:
            print('\n종료')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',  default=None,   help='dataset_bfmc_v2 루트 (기본: 자동감지)')
    parser.add_argument('--split', default='all',  help='train / valid / test / all (기본: all)')
    parser.add_argument('--port',  type=int, default=5003)
    parser.add_argument('--start', type=int, default=None, help='시작 프레임 번호 (1부터)')
    a = parser.parse_args()
    BFMCv2Annotator(data_root=a.data, split=a.split, port=a.port, start_frame=a.start).run()
