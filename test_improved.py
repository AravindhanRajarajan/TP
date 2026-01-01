import cv2
import numpy as np
import os
import argparse
import json
import joblib 
from datetime import datetime
import torch
import torch.nn as nn
from torchvision import models, transforms

               
DEFAULT_IMAGE_PATH = "elasto465.png"
OUTPUT_BASE_DIR = "outputs"
RF_MODEL_PATH = "final_best_model_sens.pkl"
OPTIMAL_THRESHOLD = 0.28
VARIANCE_CUTOFF = 0.004

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

from resnet_features import ResNetFeatureExtractor
from augmentation_utils import tta_generator

                                   
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

                                            
def extract_geometric_features(img_bgr):
    """
    Extracts geometric features: Centroid, Variance, Entropy, Z-scores.
    Matches logic in Phase 3 / create_fusion_dataset.py.
    """
    h, w, _ = img_bgr.shape
    
                   
    img_blur = cv2.GaussianBlur(img_bgr, (5,5), 0)
    
                                
    lab = cv2.cvtColor(img_blur, cv2.COLOR_BGR2Lab)
    pixel_values = lab.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixel_values, 3, None, criteria, 1, cv2.KMEANS_RANDOM_CENTERS)
    labels = labels.reshape((h, w))
    
                                                               
    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    
    cx1, cy1, cx2, cy2 = int(w*0.25), int(h*0.25), int(w*0.75), int(h*0.75)
    best_k = -1
    best_score = -1
    
    for k in range(3):
        mask_k = (labels == k).astype(np.uint8) * 255
        sat = cv2.mean(S, mask=mask_k)[0]
        overlap = cv2.countNonZero(mask_k[cy1:cy2, cx1:cx2])
        
                                                                             
        score = sat * (1 + overlap)
        if sat < 20: score = 0                    
        
        if score > best_score:
            best_score = score
            best_k = k
            
    mask = (labels == best_k).astype(np.uint8) * 255
    
                   
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
                       
    if cv2.countNonZero(mask) < 500:
        mask = cv2.inRange(hsv, np.array([0, 40, 40]), np.array([180, 255, 255]))
    
                                       
    ys, xs = np.where(mask > 0)
    
    if len(xs) > 0:
        centroid_x = np.mean(xs)/w
        centroid_y = np.mean(ys)/h
        stiffness = V[ys, xs] / 255.0                                       
        z_mean = np.mean(stiffness)
        variance = np.var(stiffness)
        
                 
        hist = cv2.calcHist([stiffness.astype(np.float32)], [0], None, [256], [0, 1])
        hist_norm = hist.ravel() / hist.sum()
        hist_norm = hist_norm[hist_norm > 0]
        entropy = -np.sum(hist_norm * np.log2(hist_norm))
        
                         
        point_cloud = np.column_stack((xs/w, ys/h, stiffness))
    else:
        centroid_x, centroid_y, z_mean, variance, entropy = 0, 0, 0, 0, 0
        point_cloud = np.empty((0,3))
        
    features = {
        "geo_centroid_x": centroid_x,
        "geo_centroid_y": centroid_y,
        "geo_stiffness_var": variance,
        "geo_z_mean": z_mean,
        "geo_entropy": entropy
    }
    
    return features, point_cloud

import pandas as pd

                        

                      
def predict_image(image_path, model, resnet_extractor):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None: raise FileNotFoundError(f"Cannot read {image_path}")
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    resnet_vectors = []
    geo_vectors = []
    
    print("Running TTA (Test Time Augmentation)...")
    
    # Run TTA
    for aug_img_rgb in tta_generator(img_rgb):
        # 1. ResNet Features
        # Convert back to BGR for extractor consistency
        aug_img_bgr = cv2.cvtColor(aug_img_rgb, cv2.COLOR_RGB2BGR)
        resnet_vec = resnet_extractor.extract(aug_img_bgr)
        resnet_vectors.append(resnet_vec)
        
        # 2. Geometric Features
        geo_feats_dict, _ = extract_geometric_features(aug_img_bgr)
        geo_vec = [
            geo_feats_dict["geo_centroid_x"],
            geo_feats_dict["geo_centroid_y"],
            geo_feats_dict["geo_stiffness_var"],
            geo_feats_dict["geo_z_mean"],
            geo_feats_dict["geo_entropy"]
        ]
        geo_vectors.append(geo_vec)

    # Average features
    avg_resnet = np.mean(resnet_vectors, axis=0)
    avg_geo = np.mean(geo_vectors, axis=0)
    
    full_vector = np.concatenate([avg_resnet, avg_geo]).reshape(1, -1)

    # Feature Names
    feat_names = [f"feat_{i}" for i in range(512)]
    geo_names = [
        "geo_centroid_x", 
        "geo_centroid_y", 
        "geo_stiffness_var", 
        "geo_z_mean", 
        "geo_entropy"
    ]
    all_feature_names = feat_names + geo_names
    
    df_features = pd.DataFrame(full_vector, columns=all_feature_names)
    
    prob_injured = model.predict_proba(df_features)[0][1]
    
    # Get original features for logging/display (using the first one which is original)
    original_geo_feats, point_cloud = extract_geometric_features(img_bgr)
    
    return prob_injured, original_geo_feats, point_cloud

def save_results(prob, is_injured, geo_feats, point_cloud, image_path):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(OUTPUT_BASE_DIR, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    
    result_data = {
        "timestamp": datetime.now().isoformat(),
        "image": os.path.basename(image_path),
        "prediction": "INJURED" if is_injured else "HEALTHY",
        "confidence": round(prob, 4),
        "threshold_used": OPTIMAL_THRESHOLD,
        "geometric_features": geo_feats
    }
    
               
    with open(os.path.join(run_dir, "results.json"), 'w') as f:
        json.dump(result_data, f, indent=4, cls=NumpyEncoder)
        
                      
    if len(point_cloud) > 0:
        np.savetxt(os.path.join(run_dir, "tendon_point_cloud_xyz.txt"), point_cloud, fmt="%.6f")
        
        # --- Visualization Start ---
        if is_injured:
            try:
                img_vis = cv2.imread(image_path)
                if img_vis is not None:
                    h, w, _ = img_vis.shape
                    
                    # 1. Create a Spatial Map of Stiffness
                    # Initialize with median/mean to avoid zero-bias in empty areas if any
                    stiffness_vals = point_cloud[:, 2]
                    median_stiff = np.median(stiffness_vals)
                    
                    stiff_map = np.full((h, w), median_stiff, dtype=np.float32)
                    
                    # Map coordinates back to pixels
                    ex_xs = (point_cloud[:, 0] * w).astype(int)
                    ex_ys = (point_cloud[:, 1] * h).astype(int)
                    ex_xs = np.clip(ex_xs, 0, w - 1)
                    ex_ys = np.clip(ex_ys, 0, h - 1)
                    
                    # Fill the map
                    stiff_map[ex_ys, ex_xs] = stiffness_vals
                    
                    # 2. Compute Anomaly Map (Deviation from Median)
                    anomaly_map = np.abs(stiff_map - median_stiff)
                    
                    # --- NEW: Saturation Filter ---
                    # Ignore "colorless" parts (grey/white artifacts) which are not part of the elastogram.
                    hsv_vis = cv2.cvtColor(img_vis, cv2.COLOR_BGR2HSV)
                    _, s_vis, _ = cv2.split(hsv_vis)
                    # Threshold saturation (e.g. < 40 is grey)
                    # We set anomaly to 0 in low-saturation regions
                    valid_mask = s_vis > 40
                    anomaly_map[~valid_mask] = 0
                    
                    # 3. Gaussian Blur to find the "Hotspot" region
                    ksize = int(min(w, h) * 0.1) | 1 # ~10% of image size, odd number
                    anomaly_blurred = cv2.GaussianBlur(anomaly_map, (ksize, ksize), 0)
                    
                    # 4. Find the Peak Anomaly (The "Most Possible TP Area")
                    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(anomaly_blurred)
                    
                    if max_val == 0:
                        print("No valid colored anomaly found.")
                        return

                    # --- Fixed Box Logic based on Physiological Dimensions ---
                    # User Requirement: Box size ~10mm x 10mm (or 8-12mm)
                    MM_PER_PIXEL = 0.11 
                    TARGET_BOX_MM = 10.0 # 10mm box
                    
                    box_size_px = int(TARGET_BOX_MM / MM_PER_PIXEL)
                    
                    # Center is max_loc (x, y)
                    center_x, center_y = max_loc
                    
                    # Calculate coordinates
                    half_size = box_size_px // 2
                    x1 = max(0, center_x - half_size)
                    y1 = max(0, center_y - half_size)
                    x2 = min(w, center_x + half_size)
                    y2 = min(h, center_y + half_size)
                    
                    # Draw Bounding Box
                    color = (0, 0, 255) # Red for TP
                    
                    cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 3)
                    
                    # Save visualization
                    viz_path = os.path.join(run_dir, "visual_result_tp.png")
                    cv2.imwrite(viz_path, img_vis)
                    print(f"Visualization saved to {viz_path}")
                    print(f"TP Detected at Peak Deviation: {max_val:.4f} (Sat Filtered)")
                    print(f"Box Size: {box_size_px}x{box_size_px} px ({TARGET_BOX_MM}mm @ {MM_PER_PIXEL} mm/px)")
                    
                    # --- Save TP Details JSON ---
                    tp_data = {
                        "detected": True,
                        "center_x": int(center_x),
                        "center_y": int(center_y),
                        "box_size_px": int(box_size_px),
                        "box_size_mm": float(TARGET_BOX_MM),
                        "mm_per_pixel_assumed": float(MM_PER_PIXEL),
                        "peak_stiffness_deviation": float(max_val),
                        "bounding_box": {
                            "x1": int(x1),
                            "y1": int(y1),
                            "x2": int(x2),
                            "y2": int(y2)
                        }
                    }
                    with open(os.path.join(run_dir, "tp_details.json"), 'w') as f:
                        json.dump(tp_data, f, indent=4, cls=NumpyEncoder)
                    print(f"TP Details saved to {os.path.join(run_dir, 'tp_details.json')}")

            except Exception as e:
                print(f"Visualization failed: {e}")
        # --- Visualization End ---
        
    print(f"saved to {run_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", nargs='?', default=DEFAULT_IMAGE_PATH)
    args = parser.parse_args()
    
    if not os.path.exists(RF_MODEL_PATH):
        print(f"Error: Model {RF_MODEL_PATH} not found.")
        return

    print(f"Loading Model: {RF_MODEL_PATH}...")
    rf_model = joblib.load(RF_MODEL_PATH)
    
    print("Initializing Feature Extractor...")
    resnet_extractor = ResNetFeatureExtractor()
    
    print(f"\nProcessing: {args.image_path}")
    try:
        prob, geo_feats, pc = predict_image(args.image_path, rf_model, resnet_extractor)
        
                                         
        is_prob_high = prob >= OPTIMAL_THRESHOLD
        variance_val = geo_feats["geo_stiffness_var"]
        is_low_noise = variance_val < VARIANCE_CUTOFF
        
        is_injured = is_prob_high and is_low_noise
        
        print("\n" + "="*30)
        print(f"PREDICTION: {'>>> INJURED <<<' if is_injured else 'HEALTHY'}")
        print(f"Confidence: {prob:.2%} (Threshold: {OPTIMAL_THRESHOLD})")
        print(f"Variance:   {variance_val:.5f} (Cutoff: < {VARIANCE_CUTOFF}) -> {'Pass' if is_low_noise else 'FAIL (High Noise)'}")
        print("-" * 20)
        print("Geometric Features:")
        for k, v in geo_feats.items():
            print(f"  {k}: {v:.4f}")
        print("="*30)
        
        save_results(prob, is_injured, geo_feats, pc, args.image_path)
        
    except Exception as e:
        print(f"Inference Failed: {e}")

if __name__ == "__main__":
    main()
