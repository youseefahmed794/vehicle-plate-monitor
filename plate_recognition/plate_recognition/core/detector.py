# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""
detector.py - Experimental tracked plate detector
Logic: Global Plate Identity & Auto-Cleaning CSV (Highest Confidence only).
"""

import cv2
import numpy as np
import os
import re
import csv
import time
import threading
import queue
from pathlib import Path
from datetime import datetime
from difflib import SequenceMatcher
from ultralytics import YOLO
import torch
from ultralytics.nn.tasks import DetectionModel

from plate_recognition.crossing import crossing_transition
from plate_recognition.utils import VideoUtils, StatsTracker, ThreadedCameraStream, DatabaseManager

# Torch safety (older versions)
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([DetectionModel])

# Fix for MKL error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class LicensePlateDetector:
    def __init__(self, model_path=None, *, settings=None, ocr_processor=None, enable_ocr=True):
        """Legacy tracked detector. Explicit settings avoid legacy credentials.

        The safe detection-only demo is plate_recognition.demo. This class still
        writes CSV/SQLite and must be given dedicated output/database paths.
        """
        if settings is None:
            raise ValueError("Explicit nonsecret settings are required; use plate_recognition.demo for local detection")
        plate_model = Path(model_path or settings.MODEL_PATH)
        vehicle_model = Path(settings.MODELS_DIR) / 'yolov8n.pt'
        for path in (plate_model, vehicle_model):
            if not path.is_file() or path.is_symlink() or path.suffix.lower() != '.pt':
                raise ValueError("Trusted local .pt models are required; automatic downloads are disabled")
        self.settings = settings
        self.device = 'cpu'
        self.model = YOLO(str(plate_model.resolve()))
        self.model.to(self.device)
        self.model.fuse()
        self.vehicle_model = YOLO(str(vehicle_model.resolve()))
        self.vehicle_model.to(self.device)
        self.vehicle_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
        settings.setup_directories()
        self.db = DatabaseManager(settings.DB_PATH)
        self.ocr_processor = None
        if enable_ocr:
            if ocr_processor is None:
                from plate_recognition.core.ocr_processor import PlateOCRProcessor
                ocr_processor = PlateOCRProcessor(settings=settings)
            self.ocr_processor = ocr_processor
        self.MIN_PLATE_LEN = 4
        self.FUZZY_RATIO = 0.78
        self.MIN_VOTES = 3
        self.OCR_SKIP_FRAMES = 8
        self.OCR_ZONE_MARGIN = 0.35
        self.DETECT_EVERY_N_FRAMES = 3
        self.FRAME_SCALE = 0.5
        self.ocr_queue = queue.Queue(maxsize=20)
        self.ocr_running = False
        self.ocr_thread = None
        self.ocr_errors = []
        self._ocr_lock = threading.RLock()
        self._reset_session()

    def _reset_session(self):
        """Only called after the prior worker has stopped; reset clip identity."""
        if self.ocr_thread is not None and self.ocr_thread.is_alive():
            raise RuntimeError("Cannot reset a session while OCR is running")
        for name in ('track_ocr_data', 'track_to_plate', 'session_identities',
                     'track_last_ocr_frame', 'track_last_side', 'pending_crossings',
                     'plate_sessions', 'active_plates', 'vehicle_to_plate',
                     'plate_track_to_veh_track'):
            setattr(self, name, {})
        self.finalized_track_ids = set()
        self.closed_plates = set()
        self.frame_count = self.count_in = self.count_out = 0
        self.LINE_Y = self.MARGIN = self.ZONE_TOP = self.ZONE_BOTTOM = None
        self._last_vehicles = []
        self._last_plate_results = None
        self.ocr_queue = queue.Queue(maxsize=20)
        self.ocr_errors = []
        self.stats = StatsTracker()
        # Ultralytics persists trackers in predictor. A fresh predictor per clip
        # prevents recycled track IDs and cached geometry from crossing inputs.
        for model in (self.model, self.vehicle_model):
            model.predictor = None
        from uuid import uuid4
        token = uuid4().hex
        self.db.session_id = token
        self.settings.OCR_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.results_csv_path = self.settings.OCR_RESULTS_DIR / f"realtime_ocr_{token}.csv"
        self.parking_csv_path = self.settings.OCR_RESULTS_DIR / f"parking_report_{token}.csv"
        self._rewrite_csv_file()
        with open(self.parking_csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["Vehicle ID", "Plate", "Vehicle Type", "Direction", "IN Time", "OUT Time", "Duration (sec)"])

    def _start_worker(self):
        if self.ocr_processor is not None:
            self.ocr_running = True
            self.ocr_thread = threading.Thread(target=self._ocr_worker, daemon=True)
            self.ocr_thread.start()

    def close(self):
        """Drain queued OCR, stop/join the worker, then finalize this clip."""
        thread = self.ocr_thread
        if thread is None:
            return
        if thread.is_alive():
            # The sentinel follows outstanding tasks. Never clear/reset state
            # under a worker that may still hold a crop from the previous clip.
            try:
                self.ocr_queue.put(None, timeout=10)
            except queue.Full as error:
                raise RuntimeError("OCR queue did not drain; session cannot be reused") from error
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("OCR worker did not stop; session cannot be reused")
        self.ocr_running = False
        self.ocr_thread = None
        for track_id in list(self.track_ocr_data):
            self._finalize_identity(track_id)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _ocr_worker(self):
        """Every queued task is acknowledged, including skipped/error tasks."""
        while True:
            task = self.ocr_queue.get()
            try:
                if task is None:
                    return
                track_id, plate_img, vehicle_type = task
                if track_id in self.finalized_track_ids:
                    continue
                ocr_res = self.ocr_processor.process_image_from_array(plate_img)
                with self._ocr_lock:
                    if ocr_res and ocr_res['full_text']:
                        text = self._clean_plate_text(ocr_res['full_text'])
                        if len(text) >= self.MIN_PLATE_LEN:
                            details = ocr_res.get('details', [])
                            conf = sum(d.get('confidence', 0) for d in details) / len(details) if details else 0.6
                            data = self.track_ocr_data.setdefault(track_id, {'texts': [], 'confs': [], 'best_img': None, 'v_type': vehicle_type, 'best_conf': 0.0})
                            data['texts'].append(text)
                            data['confs'].append(conf)
                            if conf > data['best_conf']:
                                data['best_conf'] = conf
                                data['best_img'] = plate_img.copy()
            except Exception as error:
                self.ocr_errors.append(type(error).__name__)
            finally:
                self.ocr_queue.task_done()

    def _rewrite_csv_file(self):
        """Rewrites the entire CSV to ensure no historical duplicates remain"""
        try:
            with open(self.results_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Track ID', 'Vehicle Type', 'Plate Text', 'Confidence', 'Timestamp', 'Image Path'])
                sorted_items = sorted(self.session_identities.items(), key=lambda x: x[1]['ts'])
                for plate, data in sorted_items:
                    writer.writerow([data['tid'], data['vtype'], plate, f"{data['conf']:.4f}", data['ts'], data['path']])
        except Exception as e:
            print(f"CSV Update Error: {e}")

    def _process_single_frame(self, frame, conf_threshold, draw_bbox=True):
        try:
            with self._ocr_lock:
                for track_id, data in list(self.track_ocr_data.items()):
                    if len(data['texts']) >= 12 or (len(data['texts']) >= self.MIN_VOTES and data['confs'][-1] > 0.90):
                        self._finalize_identity(track_id)
            self.frame_count += 1
            
            # 📹 FULL-FRAME DOWNSCALE (4K -> 1080p for huge speedup)
            if self.FRAME_SCALE != 1.0:
                frame = cv2.resize(frame, None, fx=self.FRAME_SCALE, fy=self.FRAME_SCALE)
            
            h_orig, w_orig = frame.shape[:2]
            detect_w = 640
            scale = detect_w / w_orig
            detect_h = int(h_orig * scale)
            frame_resized = cv2.resize(frame, (detect_w, detect_h))

            # 🛠️ INITIALIZE GEOMETRY FIRST (Avoid crash on first frame)
            if self.LINE_Y is None:
                self.LINE_Y = int(h_orig * 0.55)
                self.MARGIN = int(h_orig * 0.02)
                self.ZONE_TOP = int(self.LINE_Y - h_orig * 0.25)
                self.ZONE_BOTTOM = int(self.LINE_Y + h_orig * 0.25)
                print(f"[INIT] Frame height={h_orig}, LINE_Y={self.LINE_Y}, ZONE=[{self.ZONE_TOP}-{self.ZONE_BOTTOM}]")

            # 🚀 DETECTION FRAME SKIPPING - only run YOLO every N frames
            run_detection = (self.frame_count % self.DETECT_EVERY_N_FRAMES == 0)
            
            if run_detection:
                # 1. Track Vehicles (UPGRADED to .track for early side memory)
                vehicle_results = self.vehicle_model.track(frame_resized, persist=True, conf=0.15, verbose=False)
                vehicles = []
                if vehicle_results[0].boxes is not None:
                    v_boxes = vehicle_results[0].boxes.xyxy.cpu().numpy()
                    v_clss = vehicle_results[0].boxes.cls.cpu().numpy()
                    v_ids = vehicle_results[0].boxes.id.cpu().numpy() if vehicle_results[0].boxes.id is not None else [None] * len(v_boxes)
                    
                    for v_box, v_cls, v_id in zip(v_boxes, v_clss, v_ids):
                        cls_id = int(v_cls)
                        if cls_id in self.vehicle_classes:
                            vx1, vy1, vx2, vy2 = map(int, v_box)
                            vehicles.append({
                                'bbox': (int(vx1/scale), int(vy1/scale), int(vx2/scale), int(vy2/scale)),
                                'type': self.vehicle_classes[cls_id],
                                'id': int(v_id) if v_id is not None else None
                            })
                self._last_vehicles = vehicles  # Cache for non-detection frames
                
                # 3. Track Plates
                results = self.model.track(frame_resized, persist=True, conf=conf_threshold, verbose=False)
                self._last_plate_results = results
            else:
                # Use cached results on non-detection frames
                vehicles = self._last_vehicles
                results = self._last_plate_results

            # 2. Monitor Vehicle Crossings BEFORE Plate Logic
            for v in vehicles:
                if v['id'] is not None:
                    vx1, vy1, vx2, vy2 = v['bbox']
                    v_y = int((vy1 + vy2) / 2)
                    
                    # Check crossing for every tracked vehicle (even if no plate yet)
                    if self.ZONE_TOP <= v_y <= self.ZONE_BOTTOM:
                        self._check_vehicle_crossing(v['id'], v_y, v['type'])

            plates_found = 0

            self._draw_line(frame)
            self._draw_counter(frame)

            # Skip plate processing if no results cached yet
            if results is None:
                self.stats.update_detection(0)
                return frame, 0

            if results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                track_ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else [None]*len(boxes)
                
                for box, conf, track_id in zip(boxes, confidences, track_ids):
                    x1, y1, x2, y2 = [int(coord/scale) for coord in box]
                    current_id = int(track_id) if track_id is not None else None
                    
                    if not current_id: 
                        # If no track ID, we still count it but can't do crossing logic
                        if draw_bbox: self._draw_box(frame, x1, y1, x2, y2, conf, "WAIT", "detecting...")
                        plates_found += 1
                        continue

                    # 🎯 Link Plate to Parent Vehicle
                    px, py = (x1 + x2) // 2, (y1 + y2) // 2
                    parent_veh_id = None
                    v_type = "vehicle"

                    for v in vehicles:
                        vx1, vy1, vx2, vy2 = v['bbox']
                        if vx1 <= px <= vx2 and vy1 <= py <= vy2:
                            parent_veh_id = v['id']
                            v_type = v['type']
                            break
                    
                    if parent_veh_id:
                        self.plate_track_to_veh_track[current_id] = parent_veh_id

                    # 🔤 Run OCR and Identity Logic
                    self._handle_identity_logic(frame, x1, y1, x2, y2, conf, current_id, v_type)
                    
                    if draw_bbox:
                        self._draw_box(frame, x1, y1, x2, y2, conf, current_id, v_type)
                    
                    plates_found += 1


                self.stats.update_detection(plates_found)
            return frame, plates_found
        except Exception:
            # Let the owning input lifecycle release resources and report failure.
            raise

    def _handle_identity_logic(self, frame, x1, y1, x2, y2, det_conf, track_id, vehicle_type):
        if self.ocr_processor is None or track_id in self.finalized_track_ids: return
        
        # 🎯 Smart OCR Zone - only run OCR near the crossing line (saves ~70% calls)
        h_orig = frame.shape[0]
        center_y = (y1 + y2) // 2
        if self.LINE_Y is not None:
            ocr_zone = int(h_orig * self.OCR_ZONE_MARGIN)
            if abs(center_y - self.LINE_Y) > ocr_zone:
                return  # Too far from line, skip OCR
        
        # ⏱️ OCR Throttling - skip if OCR ran recently for this track
        last_ocr = self.track_last_ocr_frame.get(track_id, 0)
        if self.frame_count - last_ocr < self.OCR_SKIP_FRAMES:
            return
        self.track_last_ocr_frame[track_id] = self.frame_count
        
        plate_img = frame[max(0, y1):min(frame.shape[0], y2), max(0, x1):min(frame.shape[1], x2)]
        if plate_img.size == 0 or plate_img.shape[0] < 12: return

        # 🧵 Queue for background OCR (non-blocking!)
        try:
            self.ocr_queue.put_nowait((track_id, plate_img.copy(), vehicle_type))
        except queue.Full:
            pass  # Skip if queue is full - don't block video

    def _finalize_identity(self, track_id):
        """Identity Finalization with restored skip/upgrade logic"""
        data = self.track_ocr_data.get(track_id)
        if not data or not data['texts']: return

        best_idx = np.argmax(data['confs'])
        final_text = data['texts'][best_idx]
        final_conf = data['confs'][best_idx]
        
        is_known_vehicle = False
        target_text = final_text  

        for saved_text, saved_data in list(self.session_identities.items()):
            similarity = SequenceMatcher(None, final_text, saved_text).ratio()

            if similarity >= self.FUZZY_RATIO:
                is_known_vehicle = True
                if final_conf > saved_data['conf']:
                    print(f"📈 UPGRADE | '{saved_text}' replaced by '{final_text}'")
                    del self.session_identities[saved_text]
                    is_known_vehicle = False
                else:
                    print(f"📉 SKIP | {final_text} is same as {saved_text} (Higher quality exists)")
                    self.track_to_plate[track_id] = saved_text

        if not is_known_vehicle:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{data['v_type']}_ID{track_id}_{target_text}_{ts}.jpg"
            save_path = self.settings.PLATES_DIR / filename
            
            if data['best_img'] is not None and cv2.imwrite(str(save_path), data['best_img']):
                self.session_identities[target_text] = {
                    'conf': final_conf, 'tid': track_id, 'ts': ts, 
                    'vtype': data['v_type'], 'path': str(save_path)
                }
                self.track_to_plate[track_id] = target_text
                self.finalized_track_ids.add(track_id)
                del self.track_ocr_data[track_id]
                
                # Link vehicle to plate finalized string
                if track_id in self.plate_track_to_veh_track:
                    veh_id = self.plate_track_to_veh_track[track_id]
                    self.vehicle_to_plate[veh_id] = target_text

                self._rewrite_csv_file()
                
                # 🗄️ SQLite Logging
                self.db.log_detection(
                    track_id=track_id,
                    vehicle_type=data['v_type'],
                    plate_text=target_text,
                    confidence=final_conf,
                    image_path=str(save_path)
                )

                print(f"🏆 IDENTITY COMMITTED | {target_text} (Conf:{final_conf:.2f})")

                # 🔥 Update plate for any pending crossings with this vehicle
                if track_id in self.plate_track_to_veh_track:
                    veh_id = self.plate_track_to_veh_track[track_id]
                    
                    # Update plate in active session
                    if veh_id in self.plate_sessions:
                        self.plate_sessions[veh_id]["plate"] = target_text
                        print(f"📝 Updated session for vehicle {veh_id} with plate {target_text}")
                    
                    # Update plate in database for past crossings
                    self.db.update_parking_plate(veh_id, target_text)
                    
                    # Update plate in CSV
                    self._update_parking_csv_plate(veh_id, target_text)
                    
                    # Clear pending since we've now associated the plate
                    if veh_id in self.pending_crossings:
                        del self.pending_crossings[veh_id]
                        print(f"✅ Plate {target_text} now linked to vehicle ID={veh_id}")

    def _update_parking_state(self, plate, vehicle_type):   
        """Updates last_seen. If new, registers IN time. (RESTORED)"""
        now = datetime.now()
        if plate in self.closed_plates: return

        if plate not in self.active_plates:
            self.active_plates[plate] = {
                "vtype": vehicle_type,
                "in_time": now,
                "last_seen": now
            }
            print(f"🚗 PARKING IN | {plate}")
        else:
            self.active_plates[plate]["last_seen"] = now



    def _write_parking_event(self, vehicle_id, plate, vehicle_type, direction, in_time, out_time, duration):
        with open(self.parking_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                vehicle_id,
                plate if plate else "(pending)",
                vehicle_type,
                direction,
                in_time.strftime("%H:%M:%S") if in_time else "",
                out_time.strftime("%H:%M:%S") if out_time else "",
                duration if duration is not None else ""
            ])

    def _update_parking_csv_plate(self, vehicle_id, plate_text):
        """Update plate text in parking CSV for a specific vehicle ID"""
        try:
            # Read existing CSV
            rows = []
            with open(self.parking_csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = list(reader)
            
            # Update rows with matching vehicle ID
            updated = False
            for i, row in enumerate(rows):
                if i == 0:  # Skip header
                    continue
                if len(row) > 0 and str(row[0]) == str(vehicle_id):
                    if row[1] == "(pending)" or not row[1]:
                        row[1] = plate_text
                        updated = True
            
            if updated:
                # Rewrite CSV
                with open(self.parking_csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerows(rows)
                print(f"📋 CSV updated: Vehicle {vehicle_id} → Plate {plate_text}")
        except Exception as e:
            print(f"CSV update error: {e}")


    def _draw_line(self, frame):
        if self.LINE_Y is not None:
            # Detection zone
            cv2.rectangle(
                frame,
                (0, self.ZONE_TOP),
                (frame.shape[1], self.ZONE_BOTTOM),
                (255, 255, 0),
                2
            )

            # Crossing line
            cv2.line(
                frame,
                (0, self.LINE_Y),
                (frame.shape[1], self.LINE_Y),
                (0, 0, 255),
                3
            )

    def _draw_counter(self, frame):
        """Draw IN/OUT counter box on the frame"""
        h, w = frame.shape[:2]
        
        # Box position (top-right corner)
        box_w, box_h = 180, 80
        x1, y1 = w - box_w - 20, 20
        x2, y2 = w - 20, 20 + box_h
        
        # Draw semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw border
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        
        # Draw IN count (green)
        cv2.putText(frame, f"IN: {self.count_in}", (x1 + 15, y1 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Draw OUT count (red)
        cv2.putText(frame, f"OUT: {self.count_out}", (x1 + 15, y1 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    def _register_crossing(self, vehicle_id, vehicle_type, direction):
        now = datetime.now()

        # Increment counters
        if direction == "IN":
            self.count_in += 1
        else:
            self.count_out += 1

        # Check if we already have a finalized plate for this vehicle
        plate = self.vehicle_to_plate.get(vehicle_id, None)

        # Commit crossing immediately with vehicle ID (plate may be None)
        self._commit_crossing(vehicle_id, plate, vehicle_type, direction, now)

        if not plate:
            # Store in pending so we can update plate later when OCR succeeds
            self.pending_crossings[vehicle_id] = {
                "direction": direction,
                "time": now,
                "vehicle_type": vehicle_type
            }
            print(f"🚦 VEHICLE {direction} | ID={vehicle_id} (plate pending)")
        else:
            print(f"🚦 VEHICLE {direction} | ID={vehicle_id} Plate={plate}")

    def _check_vehicle_crossing(self, veh_id, v_y, v_type):
        side, direction = crossing_transition(self.track_last_side.get(veh_id), v_y, self.LINE_Y, self.MARGIN)
        if side is not None:
            self.track_last_side[veh_id] = side
        if direction is not None:
            self._register_crossing(veh_id, v_type, direction)

    def _commit_crossing(self, vehicle_id, plate, vehicle_type, direction, event_time):
        """Commit crossing event - records immediately with vehicle ID, plate can be None"""
        if direction == "IN":
            # Store session for duration calculation on OUT
            self.plate_sessions[vehicle_id] = {
                "in_time": event_time,
                "vehicle_type": vehicle_type,
                "plate": plate
            }
            self._write_parking_event(
                vehicle_id, plate, vehicle_type, "IN", event_time, None, None
            )
            
            # SQLite Logging (IN)
            self.db.log_parking_event(
                plate_text=plate,
                vehicle_type=vehicle_type,
                direction="IN",
                in_time=event_time.isoformat(),
                vehicle_track_id=vehicle_id
            )
            
            print(f"🟢 IN | ID={vehicle_id} Plate={plate if plate else '(pending)'}")

        elif direction == "OUT":
            session = self.plate_sessions.pop(vehicle_id, None)
            if session:
                duration = int((event_time - session["in_time"]).total_seconds())
                # Use latest plate if available
                final_plate = plate or session.get("plate")

                self._write_parking_event(
                    vehicle_id, final_plate, vehicle_type, "OUT",
                    session["in_time"], event_time, duration
                )
                
                # SQLite Logging (OUT)
                self.db.log_parking_event(
                    plate_text=final_plate,
                    vehicle_type=vehicle_type,
                    direction="OUT",
                    in_time=session["in_time"].isoformat(),
                    out_time=event_time.isoformat(),
                    duration_sec=duration,
                    vehicle_track_id=vehicle_id
                )
                
                print(f"🔴 OUT | ID={vehicle_id} Plate={final_plate if final_plate else '(pending)'} | {duration}s")
            else:
                # No IN session found - just record OUT
                self._write_parking_event(
                    vehicle_id, plate, vehicle_type, "OUT", None, event_time, None
                )
                self.db.log_parking_event(
                    plate_text=plate,
                    vehicle_type=vehicle_type,
                    direction="OUT",
                    in_time=None,
                    out_time=event_time.isoformat(),
                    vehicle_track_id=vehicle_id
                )
                print(f"🔴 OUT | ID={vehicle_id} Plate={plate if plate else '(pending)'} (no IN record)")



    def _draw_box(self, frame, x1, y1, x2, y2, conf, tid, vtype):
        color = (0, 255, 0) if tid in self.finalized_track_ids else (0, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{tid} {vtype} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


    def _clean_plate_text(self, text):
        return re.sub(r'[^A-Z0-9\u0600-\u06FF]', '', text.upper())

    def process_video(self, video_path, output_name=None, conf_threshold=None, show_live=False, draw_bbox=True):
        if conf_threshold is None:
            conf_threshold = self.settings.DEFAULT_CONF_THRESHOLD
        self.close()
        self._reset_session()
        cap = cv2.VideoCapture(str(video_path))
        writer = None
        writer_size = None
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open input video")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid input video FPS")
            self.stats.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if output_name is None:
                from uuid import uuid4
                output_name = f"{Path(video_path).stem}_{uuid4().hex}_processed"
            self._start_worker()
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                self.stats.update_frame()
                processed_frame, _ = self._process_single_frame(frame, conf_threshold, draw_bbox)
                height, width = processed_frame.shape[:2]
                size = (width - width % 2, height - height % 2)
                if size != (width, height):
                    processed_frame = cv2.resize(processed_frame, size)
                if writer is None:
                    writer_size = size
                    writer = VideoUtils.get_video_writer(
                        self.settings.OUTPUT_DIR / f"{output_name}{self.settings.VIDEO_EXTENSION}", fps, *size, self.settings.VIDEO_CODEC)
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open output video writer")
                if size != writer_size:
                    raise RuntimeError("Processed frame size changed within a video")
                writer.write(processed_frame)
                self.stats.print_progress()
                if show_live:
                    display = cv2.resize(processed_frame, (self.settings.RESIZE_WIDTH, self.settings.RESIZE_HEIGHT))
                    cv2.imshow('Identity Detection', display)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show_live:
                cv2.destroyAllWindows()
            self.close()

    def process_camera(self, camera_id=0, conf_threshold=None, record_output=True):
        if conf_threshold is None: conf_threshold = self.settings.DEFAULT_CONF_THRESHOLD
        
        self.close()
        self._reset_session()
        print("Connecting to camera...")
        stream = ThreadedCameraStream(camera_id).start()
        
        self.stats = StatsTracker()
        self.session_identities = {}
        
        try:
            self._start_worker()
            while not stream.stopped:
                ret, frame = stream.read()
                if not ret: 
                    print("Stream lost or ended.")
                    break
                
                self.stats.update_frame()
                processed_frame, plates_count = self._process_single_frame(frame, conf_threshold, draw_bbox=True)
                
                self.stats.print_progress()
                
                display = cv2.resize(processed_frame, (self.settings.RESIZE_WIDTH, self.settings.RESIZE_HEIGHT))
                cv2.imshow('Live Detection', display)
                
                if cv2.waitKey(1) & 0xFF == ord('q'): 
                    break
        finally:
            stream.stop()
            self.close()
            cv2.destroyAllWindows()

