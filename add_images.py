import os
import shutil
from pathlib import Path

def add_images_from_folder(source_folder, target_person_folder, max_images=100):
    """
    Copy images from source folder to target person folder
    """
    # Create target folder if it doesn't exist
    if not os.path.exists(target_person_folder):
        os.makedirs(target_person_folder)

    # Get all image files from source
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    source_path = Path(source_folder)

    if not source_path.exists():
        print(f"Source folder {source_folder} does not exist!")
        print("Please create the folder and add your face images there first.")
        return

    image_files = []
    for ext in image_extensions:
        image_files.extend(source_path.glob(f'**/*{ext}'))
        image_files.extend(source_path.glob(f'**/*{ext.upper()}'))

    if not image_files:
        print(f"No image files found in {source_folder}")
        print("Supported formats: JPG, PNG, BMP, TIFF, GIF")
        return

    print(f"Found {len(image_files)} images in {source_folder}")

    # Copy images (up to max_images)
    copied = 0
    for i, img_path in enumerate(image_files[:max_images]):
        target_name = "03d"
        target_path = os.path.join(target_person_folder, target_name)

        try:
            shutil.copy2(str(img_path), target_path)
            copied += 1
            print(f"Copied: {target_name}")
        except Exception as e:
            print(f"Error copying {img_path}: {e}")

    print(f"\nSuccessfully copied {copied} images to {target_person_folder}")
    print("You can now run: python src/preprocess.py")

if __name__ == "__main__":
    # Change this path to where your images are located
    source_folder = r"C:\Users\ranat\Pictures\MyFaceImages"  # <-- EDIT THIS PATH

    target_folder = "dataset/person1"

    print("Face Image Import Helper")
    print("========================")
    print(f"Source folder: {source_folder}")
    print(f"Target folder: {target_folder}")
    print()
    print("Instructions:")
    print("1. Create a folder with your face images")
    print("2. Edit the source_folder path above to point to your images")
    print("3. Run this script")
    print()

    # Ask user to confirm
    response = input("Do you want to proceed? (y/n): ").lower().strip()
    if response == 'y':
        add_images_from_folder(source_folder, target_folder)
    else:
        print("Please edit the source_folder path in this script and run again.")