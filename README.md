# American Sign Language (ASL) Recognition

Recognizes 24 static ASL letters from a hand image using classical computer vision and an SVM classifier, with a desktop GUI.

**Pipeline:** Preprocessing → Hand segmentation → Feature extraction (183 features) → SVM → Letter

# Dataset
- The dataset contains images representing 24 static ASL alphabet labels from ASL-Alphabet kaggle.
- Labels: A–Z (excluding J and Z because they require motion).
- Image Size: 200 × 200 pixels.
- Dataset Split: Training and Testing.

1. Image Preprocessing
- Image Cropping: Removes 5 pixels from each border to eliminate the blue edges.
- Image Resizing: Resizes all images to 200 × 200 pixels.
- Gaussian Blur: Reduces unwanted image noise and smooths the image.
- Sharpening: Enhances image details and edges using a sharpening kernel.
- Conditional Gamma Correction: Brightens dark images using a gamma transformation when the average grayscale intensity is below 130.

2. Dataset Preparation
- The dataset preparation module performs the following operations:
- Extracts selected images from the original dataset.
- Divides the images into training and testing sets.
- Organizes images into separate folders according to their alphabet labels.
- Applies preprocessing to the training & testing dataset.
- Applies data augmentation to the training images.
- Dataset Splitting
   - Training set: 200 original images per letter, plus 5 augmented copies of each = 1,200 images per letter (28,800 in total).
   - Test set: 50 original images per letter (1,200 in total), without augmentation.
   - The images are selected at regular intervals from the original dataset.

3. Data Augmentation
- Data augmentation is applied to the training dataset to increase image diversity and help the model generalize better.
- The following techniques are used:
   - Rotates images by +10° and -10°.
   - Brightness Adjustment
   - Creates brighter and darker versions.
   - Gaussian Noise
   - Each original training image generates five augmented versions:
     - Left Rotation.
     - Right Rotation.
     - Bright.
     - Dark.
     - Gaussian Noise.

## Hand Segmentation (Person 2)

- Hand segmentation is applied to extract the hand from each sign language image using classical computer vision techniques without deep learning.
- The process generates a binary mask for each image, separating the hand from the background.

### 1. Lighting Detection
- Detects the lighting condition in each image:
  - Backlit: When the light source is behind the hand, making it appear as a dark silhouette.
  - Front-lit: When the hand is directly illuminated.
- Uses different segmentation techniques depending on the lighting condition.

### 2. Hand Segmentation Techniques
- **Median Blur:** Reduces noise, especially in augmented images.
- **Multi-Otsu Thresholding:** Divides image intensities into three classes to separate the hand from the background.
  - Backlit Images: Uses grayscale intensity and selects the darkest region.
  - Front-lit Images: Uses the Cr channel from the YCrCb color space and selects the skin-colored region.
- **GrabCut:** Refines the initial hand segmentation in front-lit images using the selected hand region as a seed.

### 3. Mask Refinement
- Applies morphological Opening and Closing to remove noise and improve the mask.
- Removes unwanted ceiling and wall strips from the segmented region.
- Keeps the largest connected component representing the hand.
- Fills small holes while preserving important gaps inside hand signs, such as letters O, D, and F.

### 4. Wrist Cropping
- Removes the forearm while keeping the palm and fingers.
- Uses the distance transform to estimate the palm center and determine the wrist direction.
- Applies a straight cut across the wrist.
- Can be disabled to keep the entire forearm.

### 5. Output Generation
- Processes all images in both training and testing datasets.
- Generates one binary mask for each input image.
- Output masks have the same dimensions as the original images.
- Mask pixel values:
  - 0: Background.
  - 255: Hand.
- Saves masks in separate folders according to the dataset split and alphabet label.
- Skips masks that have already been generated, allowing the process to resume without repeating completed work.
- Generates a `failures.txt` file listing suspicious masks for further inspection.
- Exports all segmentation masks into one ZIP file named `segmentation_masks_train_test.zip`.

### Libraries and Tools Used
- Python, Google Colab, OpenCV, Matplotlib, NumPy, Scikit-image, OS, Zipfile, Time, Shutil.

## Shape Feature Extraction (Person 3)

- Extracts a **23-element `float32` shape feature vector** from each binary hand mask (`0/255`), returning all zeros for empty or failed masks (`area < 50` pixels).

### The 23 Features
1. **Contour-free area, bounding box & internal boundary:** `area_ratio`, `aspect_ratio`, `extent`, `boundary_ratio`
2. **Convex hull & convex difference:** `solidity`, `convex_diff_ratio`, `concavity_count` (components > 2% of hull area), `largest_concavity_ratio`
3. **Hole filling:** `hole_count` (holes > 0.5% of hand area), `hole_area_ratio`
4. **Skeleton & hit-or-miss:** `endpoint_count`, `skeleton_length_ratio`
5. **Moments:** `centroid_x_rel`, `centroid_y_rel`, `orient_cos`, `orient_sin` (double-angle weighted by elongation strength), `nu20`, `nu11`, `nu02`, `nu30`, `nu21`, `nu12`, `nu03`

### Tools Used
- **Methods:** Contour-free area and tight bounding box, morphological internal boundary (3×3 cross erosion on padded crop), convex hull, convex difference, 8-connected components, hole filling, skeletonization, hit-or-miss transform (8 endpoint kernels), and spatial/central/normalized image moments.
- **Libraries:** Python, OpenCV (`cv2`), NumPy, SciPy (`ndimage`), scikit-image (`morphology`), Matplotlib.

### How to Run
```powershell
.venv\Scripts\python.exe extract_features.py
.venv\Scripts\python.exe plot_features.py
```
`extract_features.py` automatically unzips `segmentation_masks_train_test.zip` into `segmentation_masks/` if it is not already extracted.

### Outputs
- `shape_features.npz` — keys: `feature_names` (`23`), `X_train` `(28800, 23)` with `308` empty masks, `y_train`, `names_train`, `X_test` `(1200, 23)` with `4` empty masks, `y_test`, `names_test`.
- `solidity_per_letter.png` — boxplot of training-set solidity per ASL letter (excluding empty masks).
- `feature_steps.png` — visual check of mask, convex difference, holes, and skeleton for sample `B`, `C`, `F`, `V` masks.

## Feature Extraction (Person 4)

160 features per image: chain code histograms (8 + 8), GLCM (12),
finger features (4) and a Sobel gradient grid (128).

| File | Purpose |
| --- | --- |
| `contour_features.py` | Builds `contour_features.npz` |
| `ablation.py` | Ablation study, writes `ablation_results.csv` |
| `edge_comparison.py` | Sobel vs Prewitt vs Canny |
| `orb_features.py` | ORB + Bag of Visual Words experiment (not in the final features) |

Run after extracting the image and mask archives into
`images_train/`, `images_test/` and `segmentation_masks/`:

```
python contour_features.py
python ablation.py
```

5-fold GroupKFold accuracy on the training set: 86.99% with the shape
features alone, 94.71% with the shape and contour features together.
The test set was not used.
### Usage for Person 5
```python
import numpy as np
from features import FEATURE_NAMES, shape_features

# Single 2-D uint8 binary mask (0/255) -> float32 array of shape (23,)
vec = shape_features(mask)

# Precomputed dataset features
data = np.load("shape_features.npz")
feature_names = list(data["feature_names"])
X_train, y_train, names_train = data["X_train"], data["y_train"], data["names_train"]
X_test, y_test, names_test = data["X_test"], data["y_test"], data["names_test"]
```

## Classification (Final Model)

- The GUI uses an SVM on the 23 shape features and 160 contour features (183 in total), scaled with `StandardScaler`. ORB features are not used.
- `train_model.py` trains the model on the training features and saves it as `model.joblib`.
- **Test accuracy of `model.joblib`: 84.33%** on the 1,200 test images.
- `Person5_Classification_Evaluation.ipynb` compares SVM, KNN and Random Forest using shape, contour and ORB features, so its results and `confusion_matrix_test.png` do not describe the GUI model.

## Graphical User Interface

`gui.py` (built with CustomTkinter) provides:

- **Recognition:** load an image or capture one with the camera (hand inside the green square). Shows the original image, preprocessed image, hand mask, contour with convex hull, solidity, the predicted letter and the top 3 ranked letters (a ranking, not a confidence score).
- **Results:** test accuracy, most confused letter pairs and the confusion matrix of `model.joblib`.
- **Pipeline** and **About:** a short description of the project stages.

`segmentation.py` contains the segmentation code from Person 2's notebook, so the GUI can import it.

## How to Run the GUI

```
pip install customtkinter pillow opencv-python numpy scipy scikit-image scikit-learn joblib
python gui.py
```

Keep these files in the same folder: `gui.py`, `preprocess.py`, `segmentation.py`, `features.py`, `contour_features.py`, `model.joblib`, `shape_features.npz` and `contour_features.npz`.

If `model.joblib` fails to load because of a different scikit-learn version, rebuild it with `python train_model.py`.

**Note:** upload original images, not images from `test.zip`, which are already preprocessed. Accuracy on live camera images may be lower than on the test set.
