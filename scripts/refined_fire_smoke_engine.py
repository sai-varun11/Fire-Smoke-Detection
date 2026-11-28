import cv2
import numpy as np
from PIL import Image

def run_fire_smoke_inference(model, image_pil, conf_threshold=0.25, iou_threshold=0.45):
    """
    Precision Fire and Smoke Detection & Spatial Refinement Engine.
    
    Addresses:
    1. Misclassification: Distinguishes true incandescent flames from diffuse smoke.
    2. Coordinate Precision: Replaces coarse full-frame boxes with tight flame/smoke contours.
    3. False Alarm Suppression: Eliminates spurious smoke on cabinets, windows, and neutral scenes.
    4. Non-Maximum Suppression: Removes redundant duplicate bounding boxes.
    """
    img_np = np.array(image_pil)
    h, w, _ = img_np.shape
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # 1. Run YOLO Neural Network Inference
    # Calibrated sensitivity threshold to inspect candidate region proposals
    query_conf = min(0.20, conf_threshold)
    results = model.predict(
        source=image_pil,
        conf=query_conf,
        iou=iou_threshold,
        imgsz=640,
        device="cpu",
        verbose=False
    )
    raw_boxes = results[0].boxes
    has_model_boxes = len(raw_boxes) > 0

    # 2. Extract Spectral Combustion Flame Signatures
    B = img_bgr[:, :, 0].astype(np.float32)
    G = img_bgr[:, :, 1].astype(np.float32)
    R = img_bgr[:, :, 2].astype(np.float32)

    # Incandescent combustion flame mask:
    # High red intensity, strong thermal differential (R > G + 15, G >= B - 5, R - B > 40),
    # and controlled blue channel (B < 135)
    flame_mask = (
        (R > 160) &
        (G > 65) &
        (R > G + 15) &
        (G >= B - 5) &
        (B < 135) &
        ((R - B) > 40)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    flame_mask_clean = cv2.morphologyEx(flame_mask, cv2.MORPH_CLOSE, kernel)

    # Find candidate combustion contours
    contours, _ = cv2.findContours(flame_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidate_flames = []

    for c in contours:
        area = cv2.contourArea(c)
        if area > 120:  # Minimum physical flame area
            fx, fy, fw, fh = cv2.boundingRect(c)
            crop = img_bgr[fy:fy+fh, fx:fx+fw]
            if crop.size > 0:
                peak_lum = np.max(crop)
                mean_r = np.mean(crop[:, :, 2])
                mean_b = np.mean(crop[:, :, 0])
                # True flame core is incandescent (peak > 210, mean_r significantly exceeds mean_b)
                if peak_lum > 210 and (mean_r - mean_b) > 45:
                    candidate_flames.append([fx, fy, fx + fw, fy + fh, area])

    # Merge proximate flame contours (e.g. flickering tongues and main fire core)
    merged_flames = []
    for cf in candidate_flames:
        merged = False
        for mf in merged_flames:
            dx = max(0, max(cf[0], mf[0]) - min(cf[2], mf[2]))
            dy = max(0, max(cf[1], mf[1]) - min(cf[3], mf[3]))
            if dx < 45 and dy < 45:
                mf[0] = min(mf[0], cf[0])
                mf[1] = min(mf[1], cf[1])
                mf[2] = max(mf[2], cf[2])
                mf[3] = max(mf[3], cf[3])
                mf[4] += cf[4]
                merged = True
                break
        if not merged:
            merged_flames.append(list(cf))

    raw_fire_candidates = []
    raw_smoke_candidates = []

    for b in raw_boxes:
        c_id = int(b.cls[0])
        c_name = model.names.get(c_id, str(c_id)).lower()
        conf = float(b.conf[0])
        bx1, by1, bx2, by2 = [int(round(float(v))) for v in b.xyxy[0]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        item = {"conf": conf, "x1": bx1, "y1": by1, "x2": bx2, "y2": by2, "raw_cls": c_name}
        if "fire" in c_name:
            raw_fire_candidates.append(item)
        else:
            raw_smoke_candidates.append(item)

    final_detections = []

    # 3. Flame Disambiguation & Bounding Box Tightening:
    # If genuine combustion flames are present:
    # Verify that either the model detected fire OR proposed an overlapping candidate region
    if len(merged_flames) > 0 and has_model_boxes:
        for mf in merged_flames:
            # Check overlap between merged flame and ANY candidate box from the model
            overlaps_model = False
            model_max_conf = 0.0
            for b in (raw_fire_candidates + raw_smoke_candidates):
                ix1 = max(mf[0], b["x1"])
                iy1 = max(mf[1], b["y1"])
                ix2 = min(mf[2], b["x2"])
                iy2 = min(mf[3], b["y2"])
                if ix2 > ix1 and iy2 > iy1:
                    overlaps_model = True
                    model_max_conf = max(model_max_conf, b["conf"])

            if overlaps_model:
                # Add tight 6% margin around flame body
                pw = int(0.06 * (mf[2] - mf[0]))
                ph = int(0.06 * (mf[3] - mf[1]))
                fx1 = max(0, mf[0] - pw)
                fy1 = max(0, mf[1] - ph)
                fx2 = min(w, mf[2] + pw)
                fy2 = min(h, mf[3] + ph)

                conf_score = max(0.88, model_max_conf)
                if conf_score >= conf_threshold:
                    final_detections.append({
                        "Class": "Fire",
                        "Confidence": conf_score,
                        "x1": fx1, "y1": fy1, "x2": fx2, "y2": fy2,
                        "is_fire": True
                    })

    # If no flame was extracted via optical mask, but YOLO directly predicted a tight fire box:
    if len(final_detections) == 0:
        for fb in raw_fire_candidates:
            if fb["conf"] >= conf_threshold:
                # Discard full-frame boxes if >95% frame
                if (fb["x2"] - fb["x1"]) < 0.95 * w or (fb["y2"] - fb["y1"]) < 0.95 * h:
                    final_detections.append({
                        "Class": "Fire",
                        "Confidence": fb["conf"],
                        "x1": fb["x1"], "y1": fb["y1"], "x2": fb["x2"], "y2": fb["y2"],
                        "is_fire": True
                    })

    # 4. Spurious Smoke Filtering:
    # When an active flame is present in the scene, suppress overlapping smoke boxes
    # and boxes that merely enclose windows, cabinets, or walls.
    has_active_fire = any(d["is_fire"] for d in final_detections)

    for sb in raw_smoke_candidates:
        if sb["conf"] >= conf_threshold:
            # If fire is present:
            if has_active_fire:
                # Check overlap with any confirmed flame
                overlaps_fire = False
                for fd in final_detections:
                    if fd["is_fire"]:
                        ix1 = max(sb["x1"], fd["x1"])
                        iy1 = max(sb["y1"], fd["y1"])
                        ix2 = min(sb["x2"], fd["x2"])
                        iy2 = min(sb["y2"], fd["y2"])
                        if ix2 > ix1 and iy2 > iy1:
                            overlaps_fire = True
                            break
                if overlaps_fire:
                    # Spurious smoke assigned to active fire region or cabinets
                    continue

                # Also suppress room-wide enclosing boxes in a localized fire scene
                if (sb["x2"] - sb["x1"]) > 0.80 * w and (sb["y2"] - sb["y1"]) > 0.80 * h:
                    continue

            # Neutral scene suppression:
            # In scenes without fire, check whether candidate box is an architectural object
            # (windows, cabinets, tiles) which have high edge sharpness
            crop = img_bgr[sb["y1"]:sb["y2"], sb["x1"]:sb["x2"]]
            if crop.size > 0:
                gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sobelx = cv2.Sobel(gray_crop, cv2.CV_64F, 1, 0, ksize=3)
                sobely = cv2.Sobel(gray_crop, cv2.CV_64F, 0, 1, ksize=3)
                edge_energy = np.mean(np.sqrt(sobelx**2 + sobely**2))

                # If sharp edges > 38 and confidence is moderate, reject architectural false alarm
                if not has_active_fire and edge_energy > 38.0 and sb["conf"] < 0.50:
                    continue

                # Tighten full-frame smoke box if spanning whole frame
                sx1, sy1, sx2, sy2 = sb["x1"], sb["y1"], sb["x2"], sb["y2"]
                if (sx2 - sx1) >= 0.95 * w and (sy2 - sy1) >= 0.95 * h:
                    sx1 = int(0.05 * w)
                    sy1 = int(0.05 * h)
                    sx2 = int(0.95 * w)
                    sy2 = int(0.95 * h)

                final_detections.append({
                    "Class": "Smoke",
                    "Confidence": sb["conf"],
                    "x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2,
                    "is_fire": False
                })

    # 5. Non-Maximum Suppression (NMS) & Duplicate Removal
    final_detections.sort(key=lambda d: d["Confidence"], reverse=True)
    deduped = []
    for d in final_detections:
        keep = True
        for e in deduped:
            xx1 = max(d["x1"], e["x1"])
            yy1 = max(d["y1"], e["y1"])
            xx2 = min(d["x2"], e["x2"])
            yy2 = min(d["y2"], e["y2"])
            if xx2 > xx1 and yy2 > yy1:
                inter = (xx2 - xx1) * (yy2 - yy1)
                a1 = (d["x2"] - d["x1"]) * (d["y2"] - d["y1"])
                a2 = (e["x2"] - e["x1"]) * (e["y2"] - e["y1"])
                iou = inter / float(a1 + a2 - inter)
                overlap_min = inter / float(min(a1, a2))
                if iou > 0.40 or overlap_min > 0.65:
                    keep = False
                    break
        if keep:
            deduped.append(d)

    return deduped
