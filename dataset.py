import os
import shutil
import cv2
import matplotlib.pyplot as plt
import numpy as np
from preprocess import preprocess


def split_data(here):
    source = os.path.join(here, "asl_alphabet_train", "asl_alphabet_train")
    target = os.path.join(here, "dataset")
    letters = "ABCDEFGHIKLMNOPQRSTUVWXY"          
    parts = {"train": range(1, 2401, 12), "test": range(2401, 3001, 12)}

    for letter in letters:
        for part, numbers in parts.items():
            folder = os.path.join(target, part, letter)
            os.makedirs(folder, exist_ok=True)
            for n in numbers:
                name = f"{letter}{n}.jpg"
                shutil.copy(os.path.join(source, letter, name), os.path.join(folder, name))
        print(letter, "done")


def augment(folder):
    random_generator = np.random.default_rng(7)

    for name in os.listdir(folder):
        if "_" in name:       
            continue

        img = cv2.imread(os.path.join(folder, name))
        height, width = img.shape[:2]
        base = name[:-4]        

        
        for angle, tag in [(10, "left"), (-10, "right")]:
            matrix = cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0)
            rotated = cv2.warpAffine(img, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(os.path.join(folder, f"{base}_{tag}.jpg"), rotated)

        brighter = cv2.convertScaleAbs(img, alpha=1.0, beta=40)
        darker = cv2.convertScaleAbs(img, alpha=1.0, beta=-40)
        cv2.imwrite(os.path.join(folder, f"{base}_bright.jpg"), brighter)
        cv2.imwrite(os.path.join(folder, f"{base}_dark.jpg"), darker)
        
        noise = random_generator.normal(0, 20, img.shape)
        noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(folder, f"{base}_noisy.jpg"), noisy)


here = os.path.dirname(os.path.abspath(__file__))
train = os.path.join(here, "dataset", "train")  

split_data(here)

for letter in os.listdir(train):
    folder = os.path.join(train, letter)
    augment(folder)
    print(letter, len(os.listdir(folder)))
print("Finished")


original = cv2.imread(os.path.join(train, "A", "A1.jpg"))
result = preprocess(original)

for i, (image, title) in enumerate([(original, "Before"), (result, "After")], 1):
    plt.subplot(1, 2, i)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
plt.show()
