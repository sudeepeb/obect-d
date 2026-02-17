from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8m.pt")  # you can use yolov8n.pt for faster

# Open video
cap = cv2.VideoCapture("video.mp4")  # or 0 for webcam

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.4)

    # Draw results
    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8 Video Detection", annotated_frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
