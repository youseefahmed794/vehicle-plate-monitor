# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 youseefahmed794
"""
ocr_processor.py - OCR processor for license plates using PaddleOCR
"""

from pathlib import Path
import cv2
import json
import csv
import re
import numpy as np
from datetime import datetime
from difflib import SequenceMatcher



class PlateOCRProcessor:
    """License plate OCR processor"""

    def __init__(self, lang='en', *, settings=None, model_dirs=None, use_gpu=False):
        """Legacy PaddleOCR 2.x adapter; explicit local bundles are mandatory.

        OCR is optional and unverified in the detection environment. No missing
        bundle is substituted with an implicit model download.
        """
        if not model_dirs or set(model_dirs) != {'det', 'rec', 'cls'}:
            raise ValueError("OCR needs explicit local det/rec/cls model directories; automatic downloads are disabled")
        for directory in model_dirs.values():
            directory = Path(directory)
            if not (directory / 'inference.pdmodel').is_file() or not (directory / 'inference.pdiparams').is_file():
                raise ValueError("OCR bundle is incomplete; no model download was attempted")
        from paddleocr import PaddleOCR
        if settings is None:
            raise ValueError("Explicit nonsecret output settings are required")
        self.ocr = PaddleOCR(use_angle_cls=True, lang=lang[0] if isinstance(lang, list) else lang,
                             use_gpu=use_gpu, show_log=False,
                             det_model_dir=str(model_dirs['det']), rec_model_dir=str(model_dirs['rec']),
                             cls_model_dir=str(model_dirs['cls']))
        self.settings = settings
        self.results_dir = settings.OCR_RESULTS_DIR
        self.results_dir.mkdir(parents=True, exist_ok=True)

    def _extract_lines(self, result):
        """Extract lines from PaddleOCR result"""
        if not result or len(result) == 0 or result[0] is None:
            return []
        res0 = result[0]
        if isinstance(res0, list):
            return res0
        lines = []
        try:
            def get_val(obj, key):
                if isinstance(obj, dict):
                    return obj.get(key)
                return getattr(obj, key, None)

            rec_texts = get_val(res0, 'rec_texts')
            rec_scores = get_val(res0, 'rec_scores')
            dt_polys = get_val(res0, 'dt_polys')
            
            if rec_texts is None:
                rec_res = get_val(res0, 'rec_res')
                if rec_res is not None:
                    rec_texts = [r[0] for r in rec_res]
                    rec_scores = [r[1] for r in rec_res]

            if rec_texts is not None and dt_polys is not None:
                scores = rec_scores if rec_scores is not None else [1.0] * len(rec_texts)
                for i in range(len(rec_texts)):
                    if not rec_texts[i]: continue
                    bbox = dt_polys[i] if i < len(dt_polys) else None
                    lines.append([bbox, (rec_texts[i], float(scores[i]))])
                return lines
        except:
            pass
        return []

    def _prepare_image(self, img):
        """Improve image quality for OCR"""
        if img is None: return None
        h, w = img.shape[:2]
        if w < 200:
            scale = 200 / w
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return img

    def process_image(self, image_path):
        """Process a single image from path"""
        if self.ocr is None: return None
        try:
            img = cv2.imread(str(image_path))
            img = self._prepare_image(img)
            if img is None: return None
            
            result = self.ocr.ocr(img)
            return self._format_result(result, image_path)
        except Exception as e:
            print(f"OCR Error ({image_path.name}): {e}")
            return None

    def process_image_from_array(self, img):
        """OCR directly from image (NumPy array)"""
        if self.ocr is None: return None
        try:
            img = self._prepare_image(img)
            result = self.ocr.ocr(img)
            lines = self._extract_lines(result)
            
            extracted = []
            for line in lines:
                try:
                    extracted.append({
                        "text": line[1][0],
                        "confidence": float(line[1][1])
                    })
                except:
                    continue
            
            full_text = " ".join([e["text"] for e in extracted])
            return {"full_text": full_text, "details": extracted}
        except:
            return None

    def _format_result(self, result, image_path):
        """Format OCR results"""
        extracted_texts = []
        lines = self._extract_lines(result)
        
        for line in lines:
            try:
                bbox = line[0]
                text = line[1][0]
                conf = line[1][1]
                extracted_texts.append({
                    'text': text,
                    'confidence': float(conf),
                    'bbox': bbox.tolist() if isinstance(bbox, np.ndarray) else bbox
                })
            except:
                continue
        
        full_text = ' '.join([item['text'] for item in extracted_texts])
        return {
            'image_path': str(Path(image_path).absolute()),
            'image_name': Path(image_path).name,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'full_text': full_text,
            'details': extracted_texts,
            'total_detections': len(extracted_texts)
        }

    def process_directory(self, directory_path=None, save_json=True):
        """Process all images in a directory"""
        if directory_path is None: directory_path = self.settings.PLATES_DIR
        directory = Path(directory_path)
        
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(directory.glob(ext))
            
        if not image_files: 
            print("No images found for OCR.")
            return []
        
        print(f"Processing {len(image_files)} images...")
        results = []
        for img_path in image_files:
            res = self.process_image(img_path)
            if res:
                results.append(res)
        
        if save_json and results: 
            self._save_results_json(results)
        return results

    def get_avg_confidence(self, ocr_result):
        """Calculate average confidence"""
        if not ocr_result or not ocr_result.get("details"): return 0.0
        return sum(d["confidence"] for d in ocr_result["details"]) / len(ocr_result["details"])

    def _normalize_text(self, text):
        """Normalize text for comparison"""
        if not text: return ""
        return re.sub(r'[^A-Z0-9]', '', text.upper())

    def refine_results(self, results):
        """Refine OCR results by deduplicating similar plates"""
        if not results: return []
        
        refined = []
        sorted_results = sorted(results, key=lambda x: self.get_avg_confidence(x), reverse=True)
        processed_ids = set()
        
        for res in sorted_results:
            norm_text = self._normalize_text(res['full_text'])
            
            id_match = re.search(r'ID(\d+)', res['image_name'])
            plate_id = id_match.group(1) if id_match else None
            
            if plate_id and plate_id in processed_ids:
                continue
                
            is_duplicate = False
            if norm_text:
                for existing in refined:
                    existing_norm = self._normalize_text(existing['full_text'])
                    if not existing_norm: continue
                    
                    if SequenceMatcher(None, norm_text, existing_norm).ratio() > 0.75: 
                        is_duplicate = True
                        break
            
            if not is_duplicate:
                refined.append(res)
                if plate_id: processed_ids.add(plate_id)
                
        return sorted(refined, key=lambda x: x['image_name'])

    def _save_results_json(self, results, refined=False):
        """Save results as JSON"""
        if refined: results = self.refine_results(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.results_dir / f"ocr_results_{timestamp}.json"
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"✅ Results saved to {path}")

    def _save_results_csv(self, results, refined=False):
        """Save results as CSV"""
        if refined: results = self.refine_results(results)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.results_dir / f"ocr_results_{timestamp}.csv"
        
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Image Name', 'Extracted Text', 'Avg Confidence', 'Timestamp', 'Path'])
            for res in results:
                writer.writerow([
                    res['image_name'],
                    res['full_text'],
                    f"{self.get_avg_confidence(res):.4f}",
                    res['timestamp'],
                    res.get('image_path', '')
                ])
        print(f"✅ CSV results saved to {path}")
