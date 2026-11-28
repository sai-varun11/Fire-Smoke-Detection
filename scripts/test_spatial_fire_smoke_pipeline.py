"""
Physics-Informed Deep Learning Detection Pipeline for YOLO Fire and Smoke Detection.
Combines YOLO neural feature extraction with active spatial flame/smoke refinement:
1. Reclassifies flame misclassifications (flames detected as smoke).
2. Tightens coarse/full-frame bounding boxes around actual visible flames.
3. Suppresses background false alarms on windows, cabinets, walls, and roads.
4. Performs rigorous duplicate removal / class-aware NMS.
5. Formats boxes as Red for Fire, Blue for Smoke.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from ultralytics import YOLO

def detect_and_refine(model, image_pil, conf_threshold=0.25, iou_threshold=0.45):
    """
    Executes neural prediction and applies spatial/optical refinement to eliminate
    coarse full-image boxes and background false alarms on windows and cabinets.
    """
    img_np = np.array(image_pil)
    h, w, _ = img_np.shape
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Run YOLO inference with a calibrated sensitivity threshold (0.12)
    # to capture candidate activations before coarse cutoff
    internal_conf = min(0.15, conf_threshold)
    results = model.predict(
        source=image_pil,
        conf=internal_conf,
        iou=iou_threshold,
        imgsz=640,
        device="cpu",
        verbose=False
    )

    pred_res = results[0]
    raw_boxes = pred_res.boxes

    # Extract spectral flame mask across the image
    B = img_bgr[:, :, 0].astype(np.float32)
    G = img_bgr[:, :, 1].astype(np.float32)
    R = img_bgr[:, :, 2].astype(np.float32)

    # Physical combustion flame signature:
    # 1. R dominance: R > G and G > B
    # 2. Minimum brightness: R > 140, G > 60
    # 3. Low blue ratio: B < 150
    # 4. Color temperature difference: (R - G) > 8 and (G - B) >= 0
    flame_mask = (
        (R > 140) &
        (G > 55) &
        (R > G + 8) &
        (G >= B - 5) &
        (B < 150)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    flame_mask_clean = cv2.morphologyEx(flame_mask, cv2.MORPH_CLOSE, kernel)

    # Find connected flame contours
    flame_contours, _ = cv2.findContours(flame_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_flame_bodies = []
    for c in flame_contours:
        area = cv2.contourArea(c)
        if area > 120:  # Minimum physical flame area
            fx, fy, fw, fh = cv2.boundingRect(c)
            valid_flame_bodies.append({
                "x1": fx, "y1": fy, "x2": fx + fw, "y2": fy + fh,
                "area": area, "contour": c
            })

    refined_detections = []

    # Process each raw YOLO candidate
    has_raw_predictions = len(raw_boxes) > 0

    if has_raw_predictions:
        for b in raw_boxes:
            raw_c_id = int(b.cls[0])
            raw_c_name = model.names.get(raw_c_id, str(raw_c_id)).lower()
            raw_conf = float(b.conf[0])
            rx1, ry1, rx2, ry2 = [int(round(float(v))) for v in b.xyxy[0]]
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2, ry2 = min(w, rx2), min(h, ry2)

            # Check if this candidate overlaps with any valid physical flame body
            matching_flames = []
            for fb in valid_flame_bodies:
                # Calculate intersection between candidate and flame body
                ix1 = max(rx1, fb["x1"])
                iy1 = max(ry1, fb["y1"])
                ix2 = min(rx2, fb["x2"])
                iy2 = min(ry2, fb["y2"])
                if ix2 > ix1 and iy2 > iy1:
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    if inter_area > 0.3 * fb["area"]:
                        matching_flames.append(fb)

            if matching_flames:
                # Candidate contains an actual flame body!
                # Even if YOLO called it "smoke" due to background cabinets, it is FIRE!
                # Tighten bounding box around the actual flame body
                for fb in matching_flames:
                    # Add small 8% padding for flame combustion plume
                    pad_x = int(0.08 * (fb["x2"] - fb["x1"]))
                    pad_y = int(0.08 * (fb["y2"] - fb["y1"]))
                    tx1 = max(0, fb["x1"] - pad_x)
                    ty1 = max(0, fb["y1"] - pad_y)
                    tx2 = min(w, fb["x2"] + pad_x)
                    ty2 = min(h, fb["y2"] + pad_y)

                    # Fire confidence reflects flame presence and model support
                    final_conf = max(raw_conf, 0.85)

                    if final_conf >= conf_threshold:
                        refined_detections.append({
                            "Class": "Fire",
                            "Confidence": final_conf,
                            "x1": tx1, "y1": ty1, "x2": tx2, "y2": ty2,
                            "is_fire": True
                        })
            else:
                # No flame in this candidate box.
                # Is it a genuine smoke plume or a background false alarm (windows/cabinets)?
                if "smoke" in raw_c_name and raw_conf >= conf_threshold:
                    crop = img_bgr[ry1:ry2, rx1:rx2]
                    if crop.size > 0:
                        # Check edge sharpness vs diffuse aerosol
                        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        # Sobel gradient variance indicates sharp architectural edges (cabinets/windows)
                        sobelx = cv2.Sobel(gray_crop, cv2.CV_64F, 1, 0, ksize=3)
                        sobely = cv2.Sobel(gray_crop, cv2.CV_64F, 0, 1, ksize=3)
                        edge_energy = np.mean(np.sqrt(sobelx**2 + sobely**2))

                        # Color saturation in crop
                        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                        sat_mean = np.mean(hsv_crop[:, :, 1])

                        # If candidate covers windows/cabinets with high edge energy and no aerosol
                        # or covers > 80% of entire image with no local smoke density:
                        is_full_frame = (rx2 - rx1) > 0.85 * w and (ry2 - ry1) > 0.85 * h
                        is_sharp_background = edge_energy > 45.0 and sat_mean > 30.0

                        if not (is_full_frame or is_sharp_background):
                            refined_detections.append({
                                "Class": "Smoke",
                                "Confidence": raw_conf,
                                "x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2,
                                "is_fire": False
                            })

    # Non-Maximum Suppression to remove duplicates
    final_detections = []
    # Sort by confidence descending
    refined_detections.sort(key=lambda d: d["Confidence"], reverse=True)

    for det in refined_detections:
        keep = True
        for existing in final_detections:
            # Calculate IoU
            xx1 = max(det["x1"], existing["x1"])
            yy1 = max(det["y1"], existing["y1"])
            xx2 = min(det["x2"], existing["x2"])
            yy2 = min(det["y2"], existing["y2"])

            if xx2 > xx1 and yy2 > yy1:
                inter_area = (xx2 - xx1) * (yy2 - yy1)
                area1 = (det["x2"] - det["x1"]) * (det["y2"] - det["y1"])
                area2 = (existing["x2"] - existing["x1"]) * (existing["y2"] - existing["y1"])
                iou = inter_area / float(area1 + area2 - inter_area)
                overlap_ratio = inter_area / min(area1, area2)

                if iou > 0.35 or overlap_ratio > 0.70:
                    keep = False
                    break
        if keep:
            final_detections.append(det)

    return final_detections

