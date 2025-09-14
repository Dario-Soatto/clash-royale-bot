import cv2
import numpy as np
from PIL import ImageGrab
import matplotlib.pyplot as plt

print("OpenCV version:", cv2.__version__)
print("Testing screenshot capability...")

# Take a screenshot of the entire screen
screenshot = ImageGrab.grab()
screenshot_array = np.array(screenshot)

print(f"Screenshot captured: {screenshot_array.shape}")
print("Setup complete! ✅")