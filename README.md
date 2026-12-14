
# Dataset
[ASL Alphabet (Kaggle, grassknoted)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- 24 static letters (J and Z are excluded because they require motion).
- 250 images per letter: 200 for training (from images 1-2400) and 50 for testing (from images 2401-3000).
- Images are sampled every 12th file to reduce near-duplicate frames.

# Augmentation (training set only)
Each training image gets 5 extra versions:

- Rotation by +10 and -10 degrees
- Brighter and darker copies (beta = +40 / -40)
- Gaussian noise (mean 0, standard deviation 20)

| Split | Per letter | Total |
| Train |   1200     | 28,800|
| Test  |    50      | 1,200 |

# Preprocessing

  preprocess(img) takes a BGR image and returns a 200x200 BGR image:
  Crop 3 pixels from each side -> Remove the blue border so it is not detected as an edge 
  Resize to 200x200  -> Give all images the same size 
  Gaussian blur (3x3, sigma = 1.0) -> Reduce noise 
  Grayscale mean  -> Check whether the image is dark (mean below 130) 
 Gamma correction (0.8), dark images only -> Brighten dark areas so the hand is clearer 

**Goal:** prepare a clean, consistent image so the hand is easier to segment in the next stage.

The saved dataset is **not** preprocessed; call the function when loading each image.