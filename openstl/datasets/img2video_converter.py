import os
import argparse
import logging
from pathlib import Path
import cv2
from tqdm import tqdm
import re

# Set up basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ImageToVideoConverter:
    """
    Converts sequences of images in a specified directory structure to video files.
    """
    def __init__(self, data_root: str, output_root: str, focus_name: str, fps: int = 15):
        """
        Initializes the converter with root directories and conversion parameters.

        Args:
            data_root: The root directory containing the image data.
            output_root: The root directory where videos will be saved.
            focus_name: The subdirectory name (e.g., 'F0') containing the images.
            fps: Frames per second for the output video.
        """
        self.data_root = Path(data_root).expanduser()
        self.output_root = Path(output_root).expanduser()
        self.focus_name = focus_name
        self.fps = fps

        if not self.data_root.is_dir():
            logging.error(f"Data root directory not found: {self.data_root}")
            raise FileNotFoundError(f"Data root not found: {self.data_root}")

        self.output_root.mkdir(parents=True, exist_ok=True)
        logging.info(f"Initialized converter for focus: {self.focus_name} at {self.fps} FPS.")
        logging.info(f"Data Root: {self.data_root}")
        logging.info(f"Output Root: {self.output_root}")

    def _generate_video_name(self, focus_dir: Path, image_count: int) -> str:
        """
        Generates the desired video file name based on the directory structure.
        
        The expected structure is: data_root / LEVEL1 / LEVEL2 / wellX / Fx
        
        Example: 
        /data_root/[Zou Guofang]43474/D2020.11.27_S00120_I0869_D/well1/F0
        
        Video Name: zou_Guofang_43474.D2020.11.27_S00120_I0869_D.well1.F0.TOTAL_IMAGES.mp4
        """
        try:
            # Get the last three levels of the path leading to the images
            # This is robust to different data_root depths
            well_dir = focus_dir.parent.name # e.g., 'well1'
            level2_dir = focus_dir.parent.parent.name # e.g., 'D2020.11.27_S00120_I0869_D'
            level2_dir = level2_dir.replace(".", "_")
            level1_dir = focus_dir.parent.parent.parent.name # e.g., '【Zou Guofang】43474'

            # Clean and format level1_dir
            # '[Zou Guofang]43474' -> 'zou_Guofang_43474'
            match = re.search(r'\【(.*?)\】(\d+)', level1_dir)
            if match:
                name_part = match.group(1).replace(' ', '_')
                id_part = match.group(2)
                level1_formatted = f"{name_part}.{id_part}".lower()
            else:
                level1_formatted = level1_dir.replace('【', '').replace('】', '').replace(' ', '_')

            # Assemble the video name
            video_name = (
                f"{level1_formatted}."
                f"{level2_dir}."
                f"{well_dir}."
                f"{self.focus_name}."
                f"Frame{image_count}.mp4"
            )
            return video_name
        except IndexError as e:
            logging.error(f"Path structure error for {focus_dir}: {e}")
            return f"ERROR_NAMING_{focus_dir.name}.mp4"

    def _extract_sort_keys(self, filename: str) -> tuple:
        """
        Extracts numerical keys from the filename for natural sorting.
        
        It primarily looks for:
        1. RUN number (e.g., RUN37 -> 37)
        2. The floating-point number in brackets (e.g., 【6.4】 -> 6.4)
        
        Args:
            filename: The name of the image file.
            
        Returns:
            A tuple of (RUN_number, bracket_number) for sorting.
        """
        # Regex to find RUN number and the floating-point number in brackets
        # Group 1: RUN number (e.g., '37' or '380')
        # Group 2: Bracket number (e.g., '6.4' or '64.0')
        match = re.search(r'RUN(\d+).*?【(.*?)】', filename, re.IGNORECASE)
        
        if match:
            run_number = int(match.group(1))
            try:
                # Use float for the bracket number to handle decimal sorting (6.4 vs 64.0)
                bracket_number = float(match.group(2)) 
            except ValueError:
                bracket_number = -1 # Default to -1 if float conversion fails
            
            return run_number, bracket_number
        
        # Fallback for filenames not matching the pattern (e.g., simple index names)
        # Use a high number for RUN and 0 for the bracket, and then the full name for stability
        # The full name is necessary for the initial sort if numbers are missing
        return (999999, 0.0)


    def convert_images(self):
        """
        Traverses the data_root, finds all image folders matching focus_name,
        and converts them to videos.
        """
        # Find all directories that match the focus_name pattern
        # Glob pattern: */*/well*/F0 (assuming the structure: LEVEL1/LEVEL2/wellX/Fx)
        # We start from the data_root
        focus_dirs = self.data_root.rglob(f"*/Well*/{self.focus_name}")
        
        processed_count = 0
        
        for focus_dir in tqdm(focus_dirs, desc="Processing directories"):
            if not focus_dir.is_dir():
                continue
                
            # 1. Collect all images in the directory and apply natural sorting
            image_files_unsorted = (
                list(focus_dir.glob('*.jpg')) + 
                list(focus_dir.glob('*.jpeg')) + 
                list(focus_dir.glob('*.png'))
            )

            if not image_files_unsorted:
                logging.warning(f"No images found in: {focus_dir}")
                continue

            # **Optimized Sorting Strategy**
            image_files = sorted(
                image_files_unsorted,
                key=lambda p: self._extract_sort_keys(p.name) + (p.name,) # Fallback to filename string if numbers are identical
            )

            if not image_files:
                logging.warning(f"No images found in: {focus_dir}")
                continue

            # 2. Get the dimensions from the first image
            first_image_path = str(image_files[0])
            frame = cv2.imread(first_image_path)
            if frame is None:
                logging.error(f"Could not read the first image: {first_image_path}")
                continue
                
            height, width, _ = frame.shape
            size = (width, height)
            image_count = len(image_files)

            # 3. Generate output video path
            video_name = self._generate_video_name(focus_dir, image_count)
            output_video_path = self.output_root / video_name

            # 4. Initialize video writer (using MP4/H.264 codec - may require specific OpenCV build)
            # FourCC code for MP4: 'mp4v' is generally safe. 'XVID' or 'MJPG' are alternatives.
            # Using 'mp4v' for cross-platform compatibility
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
            video_writer = cv2.VideoWriter(str(output_video_path), fourcc, self.fps, size)

            if not video_writer.isOpened():
                 logging.error(f"Failed to open VideoWriter for {output_video_path}. Check FourCC/Codec setup.")
                 continue

            # 5. Write frames to video
            logging.info(f"Creating video: {video_name} ({image_count} frames)")
            for image_path in image_files:
                frame = cv2.imread(str(image_path))
                if frame is not None:
                    video_writer.write(frame)
                else:
                    logging.warning(f"Skipping corrupt image: {image_path.name}")

            # 6. Release the video writer and log completion
            video_writer.release()
            processed_count += 1
            logging.info(f"Successfully created video: {output_video_path}")

        logging.info(f"Conversion complete. Total directories processed: {processed_count}")


def main():
    """
    Main function to parse command-line arguments and run the converter.
    pythhon img2video_converter.py --data_root ~/01.data/images --output_root ~/01.data/videos --focus_name F0 --fps 15
    """
    parser = argparse.ArgumentParser(
        description="Convert a sequence of images in a structured directory to a video.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--data_root', 
        type=str, 
        required=True, 
        help="Root directory containing the source images (e.g., ~/01.data/images)"
    )
    parser.add_argument(
        '--output_root', 
        type=str, 
        required=True, 
        help="Root directory to save the output videos (e.g., ~/01.data/videos)"
    )
    parser.add_argument(
        '--focus_name', 
        type=str, 
        default='F0', 
        help="The specific subdirectory name containing the images (e.g., 'F0', 'F1'). Default: F0"
    )
    parser.add_argument(
        '--fps', 
        type=int, 
        default=15, 
        help="Frames per second for the output video. Default: 15"
    )

    args = parser.parse_args()

    try:
        converter = ImageToVideoConverter(
            data_root=args.data_root,
            output_root=args.output_root,
            focus_name=args.focus_name,
            fps=args.fps
        )
        converter.convert_images()
    except FileNotFoundError as e:
        logging.error(f"Error: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    # Ensure numpy is installed, as cv2 uses it internally
    try:
        import numpy as np
        logging.info("numpy is available.")
    except ImportError:
        logging.error("numpy is required for image processing. Please install it: pip install numpy")
    
    main()