#!/usr/bin/env python3
"""
카메라 영상 녹화 → MP4 저장 (inference.py 입력용)

R : 녹화 시작 / 정지 (정지 시 MP4 자동 저장)
Q : 종료
"""

import argparse
import sys
import tty
import termios
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class VideoRecorder(Node):
    def __init__(self, output_dir: Path, fps: float, topic: str):
        super().__init__('video_recorder')
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps     = fps
        self.bridge  = CvBridge()

        self.recording   = False
        self.writer      = None
        self.frame_size  = None   # (w, h) — 첫 프레임에서 자동 감지
        self.frame_count = 0
        self.current_path: Path | None = None
        self._lock = threading.Lock()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(Image, topic, self._cb, qos)

    def _cb(self, msg: Image):
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return

        with self._lock:
            if self.frame_size is None:
                h, w = bgr.shape[:2]
                self.frame_size = (w, h)

            if not self.recording or self.writer is None:
                return

            self.writer.write(bgr)
            self.frame_count += 1

    def start_recording(self) -> str:
        with self._lock:
            if self.frame_size is None:
                return '아직 카메라 프레임 수신 전입니다. 잠시 후 다시 시도하세요.'

            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.current_path = self.output_dir / f'record_{ts}.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                str(self.current_path), fourcc, self.fps, self.frame_size
            )
            self.frame_count = 0
            self.recording = True
            return ''

    def stop_recording(self) -> Path | None:
        with self._lock:
            self.recording = False
            saved = None
            if self.writer is not None:
                self.writer.release()
                self.writer = None
                saved = self.current_path
                self.current_path = None
            return saved


def getch():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return ch


def print_status(recorder: VideoRecorder):
    if recorder.recording:
        elapsed = recorder.frame_count / recorder.fps
        status = f'\033[31m● REC\033[0m  {elapsed:5.1f}초  {recorder.frame_count}프레임'
    else:
        status = '○ IDLE'
    print(f'\r상태: {status}   ', end='', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='./videos',
                        help='MP4 저장 디렉토리')
    parser.add_argument('--fps',   type=float, default=30.0,
                        help='녹화 FPS (기본 30)')
    parser.add_argument('--topic', default='/d455f/d455f/color/image_raw',
                        help='카메라 ROS2 토픽')
    args = parser.parse_args()

    rclpy.init()
    recorder = VideoRecorder(Path(args.output), args.fps, args.topic)
    threading.Thread(target=rclpy.spin, args=(recorder,), daemon=True).start()

    print(f'저장 위치 : {Path(args.output).resolve()}')
    print(f'FPS       : {args.fps}')
    print(f'토픽      : {args.topic}')
    print('R: 녹화 시작/정지   Q: 종료\n')

    try:
        while True:
            print_status(recorder)
            key = getch().lower()

            if key == 'r':
                if recorder.recording:
                    saved = recorder.stop_recording()
                    if saved:
                        fc = recorder.frame_count
                        dur = fc / args.fps
                        print(f'\n저장 완료: {saved.name}  ({fc}프레임 / {dur:.1f}초)\n')
                else:
                    err = recorder.start_recording()
                    if err:
                        print(f'\n{err}\n')

            elif key in ('q', '\x03'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        if recorder.recording:
            saved = recorder.stop_recording()
            if saved:
                print(f'\n저장 완료: {saved}')
        print('\n종료.')
        rclpy.shutdown()


if __name__ == '__main__':
    main()
