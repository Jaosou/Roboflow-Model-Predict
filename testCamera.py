import cv2

cap = cv2.VideoCapture(0)  # ทดลอง video0

if not cap.isOpened():
    print("Cannot open video0")
    exit()


while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame. Exiting...")
        break
    
    cv2.imshow("cam0", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
