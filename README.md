# 👁️ Image Detection & Processing: From Pixels to Real-Time Object Detection

A hands-on computer vision portfolio in **Python, OpenCV, scikit-image, scikit-learn and YOLOv8**: from classical image processing (brightness, geometry, filtering, edges, morphology) to feature matching, OCR, video tracking, digit classification, real-time object detection and human pose estimation.

Most notebooks were done in the *Image Processing* course at the Technical University of Liberec (TU Liberec). The `*-assignment.ipynb` notebooks contain my solutions. The other notebooks are the lecture material I worked through. The YOLO and Pose projects are my own.

<p align="center">
  <img src="Task_5_ima-spatial_edges_hough/sudoku_lines.jpg" width="32%" alt="Hough line detection on a sudoku grid"/>
  <img src="Task_5_ima-spatial_edges_hough/sudoku_with_coordinates.jpg" width="32%" alt="Detected sudoku corners"/>
  <img src="Task_7%20%26%20Task_8%20thresholding-morphology/data/20181129_090521.jpg" width="32%" alt="Handwritten digits for classification"/>
</p>

---

## 📌 Contents
| # | Module | Topic | Highlight |
|---|---|---|---|
| 1 | [Image Threshold Processing](#1-image-threshold-processing) | Color-based thresholding | Segmenting red handwritten digits |
| 2 | [Video Processing: CamShift](#2-video-processing-camshift-object-tracking) | Object tracking in video | Tracking a mug / fruit with color histograms |
| 3 | [Brightness transformations](#3-brightness-transformations) | Histograms, LUTs, gamma | RGB histogram equalization |
| 4 | [Geometric transformations](#4-geometric-transformations) | Affine, interpolation | Inverse warping with bilinear interpolation |
| 5 | [Spatial filtering, edges & Hough](#5-spatial-filtering-edges--hough-transform) | Convolution, Canny, Hough | **Sudoku grid detection & rectification** |
| 6 | [Local features](#6-local-features--ocr) | Corners, blobs, homography, OCR | **ID-card localization + OCR** |
| 7–8 | [Thresholding, morphology & classification](#7-8-thresholding-morphology--classification) | Otsu, morphology, K-NN, SVM | **100 rice grains counted; 88 % digit accuracy (SVM)** |
| 9 | [YOLOv8 object detection](#9-yolov8-real-time-object-detection) | Deep learning detection | Real-time webcam detection |
| 10 | [Pose detection](#10-real-time-pose-detection) | Human pose estimation | 33 body landmarks + joint angle |

---

## ⚙️ Setup
```bash
git clone https://github.com/githubanooprode/Image-Detection-Processing.git
cd Image-Detection-Processing
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
jupyter notebook
```

---

## 1. Image Threshold Processing
📂 [`Image Threshold Processing_Project/`](Image%20Threshold%20Processing_Project)

Segments red handwritten numbers from a whiteboard photo using a **normalized color channel**. Instead of thresholding raw RGB (sensitive to lighting), the notebook computes a chromaticity-like ratio

$$b = \frac{3B}{R + G + B}$$

and thresholds it at 0.8. Dividing by the total intensity makes the segmentation robust to brightness changes.

<p align="center"><img src="Image%20Threshold%20Processing_Project/number.jpg" width="45%" alt="Input image with red digits"/></p>

## 2. Video Processing: CamShift object tracking
📂 [`Task_2_Video Processing/camshift.ipynb`](Task_2_Video%20Processing/camshift.ipynb) · 🎥 videos: [`hrnecek.mp4`](Task_2_Video%20Processing/hrnecek.mp4), [`fruit.mp4`](Task_2_Video%20Processing/fruit.mp4)

Implements **CamShift** step by step, then as a full tracking loop:
1. Select the object (ROI) in the first frame.
2. Build a **hue histogram** of the object (HSV color space, robust to lighting).
3. For each new frame, compute the **histogram back-projection**, a map of how likely each pixel belongs to the object.
4. Move the search window to the **center of gravity** of the back-projection (mean shift), and adapt its size and orientation (CamShift).

```mermaid
flowchart LR
    A[First frame: select ROI] --> B[Hue histogram of ROI]
    B --> C[Next frame → back-projection]
    C --> D[Mean shift to center of mass]
    D --> E[Adapt window size/angle]
    E --> C
```

## 3. Brightness transformations
📂 [`Task_3_Image_Operation_Optional/`](Task_3_Image_Operation_Optional)

Brightness/contrast change, negative, thresholding, automatic contrast adjustment, cumulative histograms, **lookup tables (LUTs)**, histogram equalization, histogram matching, gamma correction and vignetting.

**Assignment (my solution):** histogram equalization for color images, comparing
* equalizing R, G and B independently (causes color shifts),
* equalizing only the luminance channel (keeps colors natural), and
* applying a LUT computed from the grayscale image to all channels.

<p align="center">
  <img src="Task_3_Image_Operation_Optional/brightness_transformations-histogram_matching.png" width="45%"/>
  <img src="Task_3_Image_Operation_Optional/brightness_transformations-gamma_correction.png" width="45%"/>
</p>

## 4. Geometric transformations
📂 [`Task_4_ima-geom_transform/`](Task_4_ima-geom_transform)

Affine transformations (scale, shear, rotation) in **homogeneous coordinates**, forward vs. **inverse mapping**, brightness interpolation, scikit-image and OpenCV implementations, acceleration with **Numba**, and transformation estimation from point pairs.

**Assignment:** extended `warp_inv` with **bilinear interpolation** (`interp='linear'`), implemented rotation around the image center, and estimated transformations with OpenCV.

<p align="center"><img src="Task_4_ima-geom_transform/geom_transformations-bilinear_interpolation.png" width="50%"/></p>

## 5. Spatial filtering, edges & Hough transform
📂 [`Task_5_ima-spatial_edges_hough/`](Task_5_ima-spatial_edges_hough)

Noise models, averaging, **convolution** kernels (blur, sharpen, emboss, edges), separable filters, median and bilateral filters, non-local means; gradients, Sobel/compass operators, Laplacian, unsharp masking, **Canny**, and **Hough transform** for lines and circles.

<p align="center"><img src="Task_5_ima-spatial_edges_hough/spatial_filtering-convolution_animation.gif" width="40%" alt="Convolution animation"/></p>

**Assignment: sudoku grid extraction**
1. Canny edge detection on a photo of a sudoku taken at an angle.
2. Hough transform → find the 4 outer border lines.
3. Implemented `line_intersect` → computed the 4 corners: `(62.8, 141.0)`, `(593.0, 28.0)`, `(843.3, 482.7)`, `(222.9, 655.2)`.
4. Perspective transform → aligned the grid to a standard square.

| Detected lines | Outer border | Corners |
|---|---|---|
| <img src="Task_5_ima-spatial_edges_hough/sudoku_lines.jpg"/> | <img src="Task_5_ima-spatial_edges_hough/sudoku_corrected_border.jpg"/> | <img src="Task_5_ima-spatial_edges_hough/sudoku_with_coordinates.jpg"/> |

## 6. Local features & OCR
📂 [`Task_6 ima-local_features/`](Task_6%20ima-local_features)

Harris corners, Good Features to Track, Difference-of-Gaussians blobs, **MSER**, local feature matching and **homography estimation** to find a known object in a cluttered scene.

<p align="center"><img src="Task_6%20ima-local_features/data/box_in_scene.png" width="40%" alt="Object in a cluttered scene"/></p>

**Assignment: reading a Czech ID card (specimen images)**
1. Locate the ID card in the scene with feature matching + homography.
2. Rectify the card so it aligns with a template.
3. Crop the photo, surname and given name fields.
4. Read the text with **EasyOCR**.
5. Refactor everything into one function, `ocr_cze_id`, and test it on several cards.

## 7–8. Thresholding, morphology & classification
📂 [`Task_7 & Task_8 thresholding-morphology/`](Task_7%20%26%20Task_8%20thresholding-morphology)

**Otsu** and adaptive thresholding; binary dilation, erosion, opening, closing; grayscale morphology; region labeling, `connectedComponentsWithStats`, `findContours`.

**Assignment: rice grain analysis.** Removed the uneven background with a **top-hat** transform, thresholded, labeled the regions and measured them:

| Result | Value |
|---|---|
| Grains counted | **100** |
| Average length | 26.35 px |
| Average width (thickness) | 8.49 px |

**Assignment: handwritten digit classification**
* Extracted digits from photos with thresholding + connected components.
* Template matching by pixel distance, then **K-Nearest Neighbors** and **Linear SVM** from scikit-learn.
* Trained on **MNIST (70 000 digits, 80/20 train/test split)**: a **Linear SVM** on raw pixels reached **88.2 %** test accuracy, and PCA (100 components) + Linear SVM reached **81.3 %**. The trained models are saved as `linear_svc_model.pkl` and `pca_model.pkl`.

## 9. YOLOv8 real-time object detection
📂 [`Image_Detection_Yolo_Project/`](Image_Detection_Yolo_Project)

| Script | What it does |
|---|---|
| `Yolo_Basics.py` | Runs **YOLOv8-L** on a single image, displays boxes and prints classes with confidence |
| `Yolo_Webcam.py` | Real-time detection on the webcam with **YOLOv8-N**: bounding boxes are **green above 50 % confidence, red below**, labeled with class and confidence using `cvzone` |

```bash
cd Image_Detection_Yolo_Project
python Yolo_Basics.py path/to/image.jpg
python Yolo_Webcam.py           # press Ctrl+C to stop
```
Model weights download automatically on first run. The detector recognizes the 80 COCO classes (person, car, bicycle, cup, laptop, and so on).

## 10. Real-time pose detection
📂 [`Pose Detection Project/`](Pose%20Detection%20Project)

Uses **MediaPipe Pose** to detect **33 body landmarks** per frame, draws the skeleton, shows FPS, and computes the **right-elbow angle** from three landmarks (shoulder–elbow–wrist). This is the basis for exercise counting, ergonomics checks or gesture-based robot control.

```bash
cd "Pose Detection Project"
python main.py                       # webcam
python Pose_Detection.py video.mp4   # video file
```

---

## 🧠 Skills demonstrated
`Python` · `OpenCV` · `scikit-image` · `NumPy` · `SciPy` · `Numba` · `scikit-learn` (K-NN, SVM, PCA) · `EasyOCR` · `YOLOv8 (Ultralytics)` · `MediaPipe` · histogram processing · geometric transforms · convolution & filtering · edge detection · Hough transform · feature matching & homography · morphology · object tracking · OCR · classification

## 🛣️ Next steps
* Train a **custom YOLOv8 model** on a mechatronics-relevant dataset (e.g. defect detection on parts).
* Run detection on an edge device (Raspberry Pi / Jetson Nano) and drive an actuator from the result.
* Use pose landmarks to teleoperate a robot arm.

---

**Author:** Anoop Rode · [Portfolio](https://anoop.base44.app) · [LinkedIn](https://www.linkedin.com/in/anooprode)
