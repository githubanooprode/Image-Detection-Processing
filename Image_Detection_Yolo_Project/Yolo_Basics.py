"""
Run YOLOv8 object detection on a single image and show the result.

Usage:
    python Yolo_Basics.py path/to/image.jpg
The model weights (yolov8l.pt) are downloaded automatically on first run.
"""
import sys

import cv2
from ultralytics import YOLO

image_path = sys.argv[1] if len(sys.argv) > 1 else "Sources/images/pic_1.jpg"

model = YOLO("yolov8l.pt")  # large model: more accurate, slower than yolov8n
results = model(image_path, show=True)

# Print what was found
for r in results:
    for box in r.boxes:
        cls_name = model.names[int(box.cls[0])]
        print(f"{cls_name}: {float(box.conf[0]):.2f}")

cv2.waitKey(0)
cv2.destroyAllWindows()
