import cv2
import os

def capture_images(person_folder, num_images=100):
    """
    Capture images from webcam and save to person folder
    Press 'c' to capture, 'q' to quit
    """
    # Create folder if it doesn't exist
    if not os.path.exists(person_folder):
        os.makedirs(person_folder)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Try different camera indices if 0 doesn't work
    if not cap.isOpened():
        for i in range(1, 5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"Using camera index {i}")
                break

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print(f"Capturing images for {person_folder}")
    print("Press 'c' to capture image, 'q' to quit")
    print(f"Need {num_images} images")

    count = 0

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break

        # Display frame
        cv2.putText(frame, f"Captured: {count}/{num_images}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'c' to capture, 'q' to quit", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('Capture Images', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            # Save image
            img_path = os.path.join(person_folder, f"img_{count:03d}.jpg")
            cv2.imwrite(img_path, frame)
            count += 1
            print(f"Captured image {count}/{num_images}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Finished capturing {count} images for {person_folder}")

if __name__ == "__main__":
    # Capture for person 1 (you)
    capture_images("dataset/person1", 100)

    # Uncomment to capture for other people
    # capture_images("dataset/person2", 100)
    # capture_images("dataset/person3", 100)