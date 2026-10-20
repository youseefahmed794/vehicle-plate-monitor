# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""
image.py - Image utility functions
"""

import cv2


class ImageUtils:
    @staticmethod
    def draw_bounding_box(frame, x1, y1, x2, y2, confidence, color=(0, 255, 0)):
        """Draw bounding box around detected object"""
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        label = f"License Plate: {confidence:.2f}"
        label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                     (x1 + label_size[0], y1), color, -1)
        
        cv2.putText(frame, label, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        return frame
    
    @staticmethod
    def add_info_overlay(frame, frame_count, detection_count, model_name="YOLOv11-LP"):
        """Add info overlay to frame"""
        info_texts = [
            f"Frame: {frame_count}",
            f"Plates Detected: {detection_count}",
            f"Model: {model_name}"
        ]
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        for i, text in enumerate(info_texts):
            y_position = 40 + i * 20
            cv2.putText(frame, text, (20, y_position),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    @staticmethod
    def crop_with_padding(frame, x1, y1, x2, y2, padding=5):
        """Crop image with padding"""
        h, w = frame.shape[:2]
        
        x1_pad = max(0, x1 - padding)
        y1_pad = max(0, y1 - padding)
        x2_pad = min(w, x2 + padding)
        y2_pad = min(h, y2 + padding)
        
        return frame[y1_pad:y2_pad, x1_pad:x2_pad]
