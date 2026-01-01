import os
import pandas as pd
import glob
import cv2
import numpy as np
from resnet_features import ResNetFeatureExtractor
                                                                       
                                                                                      

def extract_geometric_features(img_bgr):
    """
    Extracts geometric features: Centroid, Variance, Entropy, Z-scores.
    Matches logic in test_improved.py (Legacy K-Means section).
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
        
    else:
        centroid_x, centroid_y, z_mean, variance, entropy = 0, 0, 0, 0, 0
        
    return {
        "geo_centroid_x": centroid_x,
        "geo_centroid_y": centroid_y,
        "geo_stiffness_var": variance,
        "geo_z_mean": z_mean,
        "geo_entropy": entropy
    }


def augment_image(img):
    """Yields augmented versions matching Phase 2 strategy."""
                    
    yield img, "original"
    
                
    yield cv2.GaussianBlur(img, (5,5), 2.0), "blur"
    
    # Flips
    yield cv2.flip(img, 1), "flip_h"
    yield cv2.flip(img, 0), "flip_v"

    # Rotations 90, 180, 270
    yield cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), "rot_90"
    yield cv2.rotate(img, cv2.ROTATE_180), "rot_180"
    yield cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), "rot_270"

    # Contrast
    yield cv2.convertScaleAbs(img, alpha=0.8, beta=0), "contrast_low"
    yield cv2.convertScaleAbs(img, alpha=1.2, beta=0), "contrast_high"
    
    # Color Augmentations (HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    h_p10 = (h.astype(int) + 10) % 180
    yield cv2.cvtColor(cv2.merge([h_p10.astype(np.uint8), s, v]), cv2.COLOR_HSV2BGR), "hue_p10"
    
    h_m10 = (h.astype(int) - 10) % 180
    yield cv2.cvtColor(cv2.merge([h_m10.astype(np.uint8), s, v]), cv2.COLOR_HSV2BGR), "hue_m10"

    # Brightness
    v_p20 = np.clip(v.astype(int) + 20, 0, 255).astype(np.uint8)
    yield cv2.cvtColor(cv2.merge([h, s, v_p20]), cv2.COLOR_HSV2BGR), "bright_p20"

    v_m20 = np.clip(v.astype(int) - 20, 0, 255).astype(np.uint8)
    yield cv2.cvtColor(cv2.merge([h, s, v_m20]), cv2.COLOR_HSV2BGR), "bright_m20"

    # Slight Rotations
    (h_img, w_img) = img.shape[:2]
    center = (w_img // 2, h_img // 2)
    
    M_p15 = cv2.getRotationMatrix2D(center, 15, 1.0)
    yield cv2.warpAffine(img, M_p15, (w_img, h_img)), "rot_p15"

    M_m15 = cv2.getRotationMatrix2D(center, -15, 1.0)
    yield cv2.warpAffine(img, M_m15, (w_img, h_img)), "rot_m15"
    
    # Gaussian Noise
    gauss = np.random.normal(0, 25, img.shape).astype(np.uint8)
    noisy = cv2.add(img, gauss)
    yield noisy, "noise_gauss"

def create_fusion_dataset():
                
    tp_dir = "TP"
    non_tp_dir = "Non_TP"
    output_file = "dataset_fusion.csv"
    
    if not os.path.isdir(tp_dir) or not os.path.isdir(non_tp_dir):
        print("Error: Source directories not found.")
        return

                                    
    print("Initializing ResNet18...")
    resnet = ResNetFeatureExtractor()
    
    data = []

    def process_directory(directory, label):
        print(f"Processing {label} from {directory}...")
        files = glob.glob(os.path.join(directory, "*"))
        count = 0
        
        for f in files:
            if os.path.isdir(f): continue
            
            img = cv2.imread(f)
            if img is None: continue
            
            for aug_img, aug_name in augment_image(img):
                try:
                                      
                    deep_feats_vec = resnet.extract(aug_img) 
                                                        
                    row = {f"feat_{i}": val for i, val in enumerate(deep_feats_vec)}
                    
                                           
                    geo_feats = extract_geometric_features(aug_img)
                    row.update(geo_feats)
                    
                              
                    row["filename"] = os.path.basename(f)
                    row["label"] = label
                    row["augmentation"] = aug_name
                    
                    data.append(row)
                except Exception as e:
                    print(f"Error processing {f} ({aug_name}): {e}")
            
            count += 1
            if count % 20 == 0:
                print(f"  {count} images processed...")
                
    process_directory(tp_dir, "TP")
    process_directory(non_tp_dir, "Non_TP")
    
          
    if data:
        df = pd.DataFrame(data)
        df.to_csv(output_file, index=False)
        print(f"\nFusion Dataset saved to {output_file}")
        print(f"Shape: {df.shape}")
        print("Feature Columns:", [c for c in df.columns if not c.startswith("feat_")])
    else:
        print("No data extracted.")

if __name__ == "__main__":
    create_fusion_dataset()
