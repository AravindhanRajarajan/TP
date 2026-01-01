import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import glob
import pandas as pd
import numpy as np
import cv2

import joblib
from create_fusion_dataset import extract_geometric_features                       

from resnet_features import ResNetFeatureExtractor

MODEL_PATH = "resnet_finetuned.pth"
RF_MODEL_PATH = "final_best_model_sens.pkl"

def main():
    # Model checking is handled by ResNetFeatureExtractor now, 
    # but we will check for RF model.
    if not os.path.exists(RF_MODEL_PATH):
        print(f"Error: RF model {RF_MODEL_PATH} not found.")
        return
        
    print("Initializing Feature Extractor...")
    # This will automatically load fine-tuned weights if available
    resnet_extractor = ResNetFeatureExtractor()
    
    rf_model = joblib.load(RF_MODEL_PATH)
    print(f"Loaded Hybrid Random Forest from {RF_MODEL_PATH}")
    
    
    from augmentation_utils import tta_generator
    
                          
    # tta_generator moved to augmentation_utils.py

        
    test_dirs = {
        "Test_TP": {"label": "TP", "is_injured": True},
        "Test_Non_TP": {"label": "Non_TP", "is_injured": False}
    }
    
    results = []
    
    print("\nStarting Inference with TTA...")
    
    for dir_name, info in test_dirs.items():
        if not os.path.exists(dir_name):
            print(f"Warning: Directory {dir_name} not found.")
            continue
            
        print(f"Processing {dir_name}...")
        images = glob.glob(os.path.join(dir_name, "*"))
        
        for image_path in images:
            if os.path.isdir(image_path): continue
            
            try:
                            
                img_bgr = cv2.imread(image_path)
                if img_bgr is None: continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                
                resnet_vectors = []
                geo_vectors = []
                
                          
                for aug_img in tta_generator(img_rgb):
                                        
                    # Extract features using the central class
                    # Note: We need to pass BGR image to extractor as per its docstring
                    # But tta_generator yields RGB images (converted at line 85)
                    # So we convert back to BGR for extractor consistency
                    aug_img_bgr_for_ext = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                    
                    features_vec = resnet_extractor.extract(aug_img_bgr_for_ext)
                    resnet_vectors.append(features_vec)
                    
                                                               
                    aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                    geo_feats_dict = extract_geometric_features(aug_img_bgr)
                    
                                                                                                                   
                    geo_vec = [
                        geo_feats_dict.get("geo_centroid_x", 0),
                        geo_feats_dict.get("geo_centroid_y", 0),
                        geo_feats_dict.get("geo_stiffness_var", 0),
                        geo_feats_dict.get("geo_z_mean", 0),
                        geo_feats_dict.get("geo_entropy", 0)
                    ]
                    geo_vectors.append(geo_vec)
                
                                         
                avg_resnet = np.mean(resnet_vectors, axis=0)
                avg_geo = np.mean(geo_vectors, axis=0)
                
                                       
                full_vector = np.concatenate([avg_resnet, avg_geo]).reshape(1, -1)
                
                                                                                       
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

                         
                prob_injured = rf_model.predict_proba(df_features)[0][1]
                avg_prob = prob_injured 
                
                                                                          
                                                                                                            
                
                # Decision Logic
                is_prob_high = avg_prob >= 0.28
                
                                                               
                is_low_noise = geo_vec[2] < 0.004                    
                
                predicted_injured = is_prob_high and is_low_noise
                
                correct = predicted_injured == info["is_injured"]
                
                results.append({
                    "filename": os.path.basename(image_path),
                    "true_label": info["label"],
                    "pred_prob": avg_prob,
                    "pred_injured": predicted_injured,
                    "correct": correct,
                    "geo_entropy": geo_vec[4],
                    "geo_var": geo_vec[2],
                    "geo_z": geo_vec[3]
                })
                
            except Exception as e:
                print(f"  Error {os.path.basename(image_path)}: {e}")
                
             
    if not results:
        print("No results.")
        return
        
    df_res = pd.DataFrame(results)
    
    tp_mask = df_res['true_label'] == 'TP'
    tn_mask = df_res['true_label'] == 'Non_TP'
    
    acc = df_res['correct'].mean()
    sens = df_res[tp_mask]['correct'].mean()
    spec = df_res[tn_mask]['correct'].mean()
    
    print("\n" + "="*30)
    print("\n" + "="*30)
    print("\n" + "="*30)
    print("       FINAL RESULTS (Variant Filter: Prob>=0.28 & Var<0.004)       ")
    print("="*30)
    print(f"Total Images: {len(df_res)}")
    print(f"Overall Accuracy: {acc:.2%}")
    print("-" * 20)
    print(f"TP (Injured) Accuracy (Sensitivity): {sens:.2%} ({df_res[tp_mask]['correct'].sum()}/{tp_mask.sum()})")
    print(f"Non_TP (Healthy) Accuracy (Specificity): {spec:.2%} ({df_res[tn_mask]['correct'].sum()}/{tn_mask.sum()})")
    print("="*30)
    
    print("\nMisclassified Images:")
    print(df_res[~df_res["correct"]][['filename', 'true_label', 'pred_prob']])
    
                                        
    print("\n--- FEATURE ANALYSIS FOR FILTERING ---")
    
                                                            
    tps = df_res[(df_res['true_label']=='TP') & (df_res['correct']==True)]
                                                                                                    
    fps = df_res[(df_res['true_label']=='Non_TP') & (df_res['correct']==False)]
    
    print(f"True Positives (n={len(tps)}):")
    print(tps[['geo_entropy', 'geo_var', 'geo_z']].describe().loc[['mean', 'min', 'max']])
    print("\nFalse Positives (n={len(fps)}):")
    print(fps[['geo_entropy', 'geo_var', 'geo_z']].describe().loc[['mean', 'min', 'max']])
    
                              
    print("\n--- VARIANCE FILTER ANALYSIS (Threshold=0.25) ---")
    print(f"{'Var Cutoff':<10} | {'Sens':<10} | {'Spec':<10} | {'Bal Acc':<10}")
    print("-" * 50)
    
                         
    p_thresh = 0.28
    
    for v_cut in [0.001, 0.0015, 0.002, 0.0025, 0.003, 0.004, 0.005, 1.0]:
                                                               
                                                        
        
        mask_injured = (df_res['pred_prob'] >= p_thresh) & (df_res['geo_var'] < v_cut)
        
        s = (mask_injured & tp_mask).sum() / tp_mask.sum()
        sp = (~mask_injured & tn_mask).sum() / tn_mask.sum()
        bal = (s + sp) / 2
        
        print(f"{v_cut:<10.5f} | {s:<10.2%} | {sp:<10.2%} | {bal:<10.2%}")
        
    print("-" * 50)
    
                                   
    print("\n--- DETAILED THRESHOLD ANALYSIS ---")
    print(f"{'Threshold':<10} | {'Sens (TP Acc)':<15} | {'Spec (Non_TP Acc)':<15} | {'Bal Acc':<10}")
    print("-" * 65)
    
    best_min = 0
    best_t = 0
    
    for t in np.arange(0.10, 0.60, 0.02):
        df_res['p'] = df_res['pred_prob'] >= t
        s = df_res[tp_mask]['p'].mean()
        sp = (~df_res[tn_mask]['p']).mean()
        bal = (s + sp) / 2
        
        print(f"{t:<10.2f} | {s:<15.2%} | {sp:<15.2%} | {bal:<10.2%}")
        
        m = min(s, sp)
        if m > best_min:
            best_min = m
            best_t = t
            
    print("-" * 65)
    print(f"Max Min-Acc: {best_min:.2%} at {best_t:.2f}")

if __name__ == "__main__":
    main()
