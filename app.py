from ultralytics import YOLO
import cv2
import numpy as np
import os

model = YOLO("yolov8l.pt")

def is_blurry(image, threshold=100):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score < threshold, score

# Defines the sharpening kernel
def sharpen_image(image):
    kernel = np.array([[0,-1,0],
                       [-1,5,-1],
                       [0,-1,0]])
    return cv2.filter2D(image, -1, kernel)

def enhance_contrast(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l2,a,b)), cv2.COLOR_LAB2BGR)

script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.join(script_dir, "image4.jpeg")
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"{img_path} not found")

img = enhance_contrast(img)
blurry, score = is_blurry(img)
print("Blur score:", round(score,2))

if blurry:
   print("Blurry image detected → applying sharpening")
   img = sharpen_image(img)

try:
   results = model(img, imgsz=1280, conf=0.3)
   annotated = results[0].plot()

   text = f"Blur Score: {score:.2f} ({'Blurry' if blurry else 'Clear'})"
   color = (0, 0, 255) if blurry else (0, 255, 0)
   cv2.putText(annotated, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

   cv2.imshow("YOLO on Blurry Image", annotated)
   cv2.imwrite("output_blurry_fixed.jpg", annotated)
   cv2.waitKey(0)
   cv2.destroyAllWindows()
except Exception as e:
   print(f"An error occurred: {e}")
