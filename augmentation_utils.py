import cv2
import numpy as np

def tta_generator(img_rgb):
    """
    Yields augmented versions of the image for Test Time Augmentation (TTA).
    Input: RGB Image (H, W, 3)
    Output: Yields augmented RGB images
    """
                 
    yield img_rgb
                        
    yield cv2.flip(img_rgb, 1)
                          
    yield cv2.convertScaleAbs(img_rgb, alpha=1.2, beta=0)
                            
    yield cv2.convertScaleAbs(img_rgb, alpha=0.9, beta=0)
                        
    yield cv2.GaussianBlur(img_rgb, (3,3), 0)
