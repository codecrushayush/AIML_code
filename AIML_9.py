import cv2

# Open CCTV video
video = cv2.VideoCapture("cctv.mp4")

# Create background subtractor
detector = cv2.createBackgroundSubtractorMOG2()

while True:
    # Read video frame
    ret, frame = video.read()

    if not ret:
        break

    # Detect moving objects
    mask = detector.apply(frame)

    # Find object boundaries
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Draw boxes around detected objects
    for contour in contours:
        if cv2.contourArea(contour) > 500:
            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    # Display output
    cv2.imshow("CCTV Object Detection", frame)

    # Press Q to stop
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()