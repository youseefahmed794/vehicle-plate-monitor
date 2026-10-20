# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""Experimental legacy monitor retained for review; public execution is disabled.

Use the independent plate_recognition.demo route. This module never loads
local configuration, creates resources or sends notifications on import/help.
"""
import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    print("Legacy live monitoring is disabled in this source export. Use plate_recognition.demo.")
    return 2


def _legacy_monitor_not_a_public_entry_point():
    """Historical implementation; requires separate credential/integration review."""
    from config import DATA_DIR, BASE_DIR, MODEL_PATH, VIDEO_PATH, OUTPUT_DIR, PERSON_OUTPUT_DIR, CONF_THRESHOLD, CAMERAS, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, DB_PATH
    import cv2
    from ultralytics import YOLO
    from pathlib import Path
    from datetime import datetime
    import urllib.parse
    import threading
    import time
    import requests
    from database import DatabaseManager
    
    # ================= CONFIG =================
    # ... imports from config.py ...
    # Intrusion zone (x1, y1, x2, y2)
    INTRUSION_ZONE = (300, 200, 1000, 700)
    PERSON_SAVE_COOLDOWN = 120  # seconds (2 minutes)
    # ==========================================
    
    # Initialize Database
    db = DatabaseManager(DB_PATH)
    
    def send_telegram_alert(message, image_path=None):
        """Sends a message and optional photo to Telegram."""
        if TELEGRAM_TOKEN == "" or TELEGRAM_CHAT_ID == "YOUR_CHAT_ID_HERE":
            return
    
        try:
            if image_path:
                url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
                with open(image_path, "rb") as photo:
                    requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": message}, files={"photo": photo}, timeout=10)
            else:
                url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
                requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=10)
        except Exception as e:
            print(f"Telegram error ({type(e).__name__})")
    
    class ThreadedCapture:
        """Reads frames in a background thread to eliminate RTSP delay."""
        def __init__(self, source):
            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.ret, self.frame = self.cap.read()
            self.running = True
            self.thread = threading.Thread(target=self.update, args=(), daemon=True)
            self.thread.start()
    
        def update(self):
            while self.running:
                if self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        self.ret, self.frame = ret, frame
                    else:
                        self.ret = False
                        self.running = False
                time.sleep(0.01)
    
        def get_frame(self):
            return self.ret, self.frame
    
        def release(self):
            self.running = False
            self.thread.join(timeout=1)
            self.cap.release()
    
    def display_menu():
        print("\n--- Intrusion Monitor Menu ---")
        print("1. Live Camera Detection")
        print("2. Process single video")
        choice = input("Select option (1 or 2): ")
        
        if choice == '1':
            print("\nAvailable Cameras:")
            for key, cam in CAMERAS.items():
                print(f"{key}. {cam['desc']} ({cam['ip']})")
            cam_id = input("Select camera (1, 2, or 3): ")
            if cam_id in CAMERAS:
                c = CAMERAS[cam_id]
                safe_password = urllib.parse.quote(c['password'])
                rtsp_url = f"rtsp://{c['user']}:{safe_password}@{c['ip']}:554/Streaming/Channels/101"
                print(f"🔗 Connecting to {c['desc']}...")
                return rtsp_url, True
        
        return str(VIDEO_PATH), False
    
    # Setup
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PERSON_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    source, is_live = display_menu()
    model = YOLO(MODEL_PATH)
    
    # Handle capture based on source type
    if is_live:
        reader = ThreadedCapture(source)
        cap_ref = reader.cap
    else:
        reader = cv2.VideoCapture(source)
        cap_ref = reader
    
    if not cap_ref.isOpened():
        print("❌ Failed to open source")
        exit()
    
    writer = None
    recording = False
    last_person_save_time = {}
    
    print("Source loaded")
    print("🚀 Detection & Tracking started. Press 'q' to quit.")
    
    while True:
        if is_live:
            ret, frame = reader.get_frame()
        else:
            ret, frame = reader.read()
        
        if not ret:
            break
    
        # Track objects
        results = model.track(frame, persist=True, conf=CONF_THRESHOLD, verbose=False)
    
        car_inside_zone = False
        persons_to_save = []
        zx1, zy1, zx2, zy2 = INTRUSION_ZONE
    
        # Results[0].boxes contains all tracked objects
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
    
            for box, track_id, cls_id, conf in zip(boxes, ids, clss, confs):
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    
                # ================= VEHICLE =================
                if cls_id in [2, 3, 5, 7]:
                    inside = zx1 < cx < zx2 and zy1 < cy < zy2
                    if inside: car_inside_zone = True
                    
                    color = (0, 0, 255) if inside else (0, 255, 0)
                    label = "CAR INTRUSION" if inside else "VEHICLE"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} ID:{track_id}", (x1, y1 - 10), 0, 0.6, color, 2)
    
                    if inside and not recording:
                        recording = True
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        fps = cap_ref.get(cv2.CAP_PROP_FPS) or 30
                        w, h = int(cap_ref.get(3)), int(cap_ref.get(4))
                        out_name = OUTPUT_DIR / f"intrusion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                        writer = cv2.VideoWriter(str(out_name), fourcc, fps, (w, h))
                        print(f"🔴 Video Recording: {out_name}")
    
                # ================= PERSON =================
                elif cls_id == 0:
                    person_inside = zx1 < cx < zx2 and zy1 < cy < zy2
                    if person_inside:
                        persons_to_save.append((track_id, x1, y1, x2, y2))
                        color, label = (255, 0, 255), "PERSON INTRUSION"
                    else:
                        color, label = (0, 255, 255), "PERSON (STREET)"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} ID:{track_id}", (x1, y1 - 10), 0, 0.6, color, 2)
    
        # Save logic
        if car_inside_zone:
            current_time = time.time()
            for tid, x1, y1, x2, y2 in persons_to_save:
                # Check cooldown (2 minutes)
                allow_save = False
                if tid not in last_person_save_time:
                    allow_save = True
                else:
                    elapsed = current_time - last_person_save_time[tid]
                    if elapsed >= PERSON_SAVE_COOLDOWN:
                        allow_save = True
                
                if allow_save:
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size > 0:
                        fname = PERSON_OUTPUT_DIR / f"person_id{tid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                        cv2.imwrite(str(fname), crop)
                        last_person_save_time[tid] = current_time
                        print(f"👤 Captured Person ID {tid}: {fname}")
                        
                        # 🚨 SEND TELEGRAM ALERT
                        alert_msg = f"‼️ INTRUSION DETECTED\n👤 Person ID: {tid}\n⏰ Time: {datetime.now().strftime('%H:%M:%S')}"
                        send_telegram_alert(alert_msg, image_path=str(fname))
                        
                        # 🗄️ LOG TO DATABASE
                        db.log_event(person_id=tid, path=str(fname))
    
        # UI & Recording
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 255, 0), 2)
        if writer: writer.write(frame)
        cv2.imshow("Security Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    
    # Cleanup
    if is_live: reader.release()
    else: reader.release() if hasattr(reader, 'release') else reader.release() # Safety
    if writer: writer.release()
    db.close()
    cv2.destroyAllWindows()
    print("👋 Finished.")


if __name__ == "__main__":
    raise SystemExit(main())
