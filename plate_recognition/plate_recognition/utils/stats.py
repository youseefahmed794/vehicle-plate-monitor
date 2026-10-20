# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""
stats.py - Statistics tracking utilities
"""

import time


class StatsTracker:
    """Processing statistics tracker"""
    
    def __init__(self, display_interval=30):
        self.start_time = time.time()
        self.frame_count = 0
        self.detection_count = 0
        self.total_frames = 0
        self.display_interval = display_interval
    
    def update_frame(self):
        """Update frame counter"""
        self.frame_count += 1
    
    def update_detection(self, count=1):
        """Update detection counter"""
        self.detection_count += count
    
    def get_elapsed_time(self):
        """Get elapsed time in seconds"""
        return time.time() - self.start_time
    
    def get_fps(self):
        """Calculate frames per second"""
        elapsed = self.get_elapsed_time()
        return self.frame_count / elapsed if elapsed > 0 else 0
    
    def get_progress(self):
        """Get progress percentage"""
        if self.total_frames > 0:
            return (self.frame_count / self.total_frames) * 100
        return 0
    
    def print_progress(self, interval=None):
        """Print processing progress"""
        interval = interval or self.display_interval
        if self.frame_count % interval == 0:
            elapsed = self.get_elapsed_time()
            fps = self.get_fps()
            progress = self.get_progress()
            
            print(f"Processed {self.frame_count}/{self.total_frames} frames "
                  f"({progress:.1f}%) | FPS: {fps:.1f} | "
                  f"Plates detected: {self.detection_count}")
