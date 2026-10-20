# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
import cv2
import threading
import time
from pathlib import Path


class VideoUtils:
    @staticmethod
    def get_video_info(video_path):
        """Get video metadata"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        info = {
            'fps': int(cap.get(cv2.CAP_PROP_FPS)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / 
                       int(cap.get(cv2.CAP_PROP_FPS)) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0
        }
        cap.release()
        return info
    
    @staticmethod
    def get_video_writer(output_path, fps, width, height, codec='mp4v'):
        """Create a video writer"""
        fourcc = cv2.VideoWriter_fourcc(*codec)
        return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    @staticmethod
    def find_video_files(folder_path):
        """Find video files in a folder"""
        folder = Path(folder_path)
        extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv', '*.wmv']
        video_files = []
        
        for ext in extensions:
            video_files.extend(folder.glob(ext))
        
        return sorted(video_files)


class ThreadedCameraStream:
    """
    Continuous frame capture in a separate thread.
    Ensures that .read() always returns the absolute latest frame,
    skipping over any accumulated buffer (critical for RTSP/IP cameras).
    """
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        
        # Performance tuning for RTSP streams
        if isinstance(src, str) and src.startswith("rtsp://"):
             self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm up the stream
        for _ in range(5):
            self.stream.grab()
        
        (self.grabbed, self.frame) = self.stream.read()
        if not self.grabbed:
            print("Warning: Could not grab initial camera frame")
            self.frame = None
        else:
            self.frame = self.frame.copy()

        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            
            (grabbed, frame) = self.stream.read()
            
            if not grabbed:
                self.stop()
                return

            with self.lock:
                self.grabbed = grabbed
                self.frame = frame.copy() if grabbed else None

    def read(self):
        with self.lock:
            return self.grabbed, self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()
