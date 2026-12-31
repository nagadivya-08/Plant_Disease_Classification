import cv2
import numpy as np


def overlay(rgb, heat):
    heat = cv2.resize(heat.astype(np.float32), (rgb.shape[1], rgb.shape[0]))
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(rgb, 0.6, cv2.cvtColor(color, cv2.COLOR_BGR2RGB), 0.4, 0)
