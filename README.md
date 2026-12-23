# American Sign Language (ASL) Recognition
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
   - Train _dataset we split 1200 images per letter -> 28,800 images in train dataset.
   - train _dataset  we split 50 images per letter -> 1,200 images in test dataset.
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

## 4. Hand Segmentation (Person 2)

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
