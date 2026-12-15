# American Sign Language (ASL) Recognition

# Dataset

The dataset contains images representing 24 static ASL alphabet classes.

Classes: A–Z, (excluding J and Z because they require motion).
Image Format: JPG
Image Size: 200 × 200 pixels
Dataset Split: Training and Testing.
Dataset Structure

After running the dataset preparation script, the following structure is generated:

Project/
│
├── preprocess.py
├── dataset.py
│
├── asl_alphabet_train/
│
└── dataset/
    ├── train/
    │   ├── A/
    │   ├── B/
    │   ├── C/
    │   └── ...
    │
    └── test/
        ├── A/
        ├── B/
        ├── C/
        └── ...

1. Image Preprocessing
- The preprocessing module prepares images before they are used in the dataset.
- Image Cropping: Removes 3 pixels from each border to eliminate unnecessary edges.
- Image Resizing: Resizes all images to 200 × 200 pixels.
- Gaussian Blur: Reduces unwanted image noise and smooths the image.
- Sharpening: Enhances image details and edges using a sharpening kernel.
- Conditional Gamma Correction: Brightens dark images using a gamma transformation when the average grayscale intensity is below 130.

2. Dataset Preparation
- The dataset preparation module performs the following operations:
- Extracts selected images from the original dataset.
- Divides the images into training and testing sets.
- Organizes images into separate folders according to their alphabet labels.
- Applies preprocessing to the training& testing images.
- Applies data augmentation to the training images.
- Dataset Splitting
   - The dataset is divided as 
   - train _dataset we split 1200 images per letter -> 28,800 images.
   - train _dataset  we split 50 images per letter -> 1,200 images.
   - The images are selected at regular intervals from the original dataset.

3. Data Augmentation
- Data augmentation is applied to the training dataset to increase image diversity and help the model generalize better.
- The following techniques are used:
- Technique
- Description
- Rotation
- Rotates images by +10° and -10°.
- Brightness Adjustment
- Creates brighter and darker versions.
- Gaussian Noise
- Adds random Gaussian noise to images.
- Each original training image generates five augmented versions:
- Left Rotation.
- Right Rotation.
- Bright.
- dark.
- Gaussian Noise.
- 
This increases the number of available training samples.

 # libraries used 
 - Python,OpenCV,NumPy,Matplotlib,OS,Shutil,

