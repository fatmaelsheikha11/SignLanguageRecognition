
import cv2
import numpy as np

SIZE = 200          

def preprocess(img):

    img = img[3:-3, 3:-3]
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    
    img = cv2.GaussianBlur(img, (5, 5), 1.0)

    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)
    img = cv2.filter2D(img, -1, sharpen_kernel)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if gray.mean() < 130:
        table = np.array(
            [255 * (v / 255) ** 0.6 for v in range(256)],
            dtype=np.uint8
        )
        img = cv2.LUT(img, table)

    return img