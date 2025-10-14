import os
import argparse
import logging
import re
from pathlib import Path
import math
import pandas as pd
import cv2
from tqdm import tqdm

# Set up professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class VideoDataExtractor:
    """
    Extracts metadata and calculates split points for videos based on a fixed sequence length.
    """
    def __init__(self, input_dir: str, seq_len: int):
        """
        Initializes the extractor.

        Args:
            input_dir: The root directory containing video subfolders (classes).
            seq_len: The fixed length (in frames) for video segmentation.
        """
        self.input_dir = Path(input_dir).expanduser()
        self.seq_len = seq_len
        self.results = []
        
        if not self.input_dir.is_dir():
            logging.error(f"Input directory not found: {self.input_dir}")
            raise FileNotFoundError(f"Input directory not found: {self.input_dir}")
            
        logging.info(f"Initialized VideoDataExtractor for directory: {self.input_dir}")
        logging.info(f"Segmentation sequence length: {self.seq_len} frames.")

    def _extract_metadata(self, video_path: Path) -> dict:
        """
        Extracts structural and frame-count metadata from a video file.

        Args:
            video_path: Path object for the video file.

        Returns:
            A dictionary containing structural info and total frames, or None on failure.
        """
        video_name = video_path.stem
        
        # 1. Extract structural info (class and name)
        # Assuming folder name (parent.name) is the class (e.g., 'F1')
        video_class = video_path.parent.name
        
        # Extract base name (e.g., 'chen_xianghua.56412') from the filename
        # Filename example: chen_xianghua.56412.D2024.04.23_S00432_I0869_D.Well8.F0.Frame791
        # The base name is the first two parts of the dot-separated string
        name_parts = video_name.split('.')
        base_name = f"{name_parts[0]}.{name_parts[1]}" if len(name_parts) >= 2 else video_name

        # 2. Get total frame count using OpenCV
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logging.warning(f"Failed to open video file: {video_path.name}")
            return None
        
        # Use CAP_PROP_FRAME_COUNT to get the total number of frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        
        if total_frames <= 0:
            logging.warning(f"Video {video_path.name} reported 0 or less frames.")
            return None

        # Extract the 'FrameXXX' number from the end of the filename if present
        # This is for documentation/verification, not used in calculation
        frame_match = re.search(r'Frame(\d+)$', name_parts[-1]) if name_parts else None
        
        return {
            'root': str(self.input_dir),
            'class': video_class,
            'name': base_name,
            'filename': video_path.name,
            'total_frames': total_frames,
            'recorded_frames': int(frame_match.group(1)) if frame_match else total_frames
        }

    def _calculate_segments(self, metadata: dict) -> list:
        """
        Calculates the start and end frame points for segmentation.

        Args:
            metadata: Dictionary containing video metadata, including 'total_frames'.

        Returns:
            A list of segment dictionaries.
        """
        total_frames = metadata['total_frames']
        segments = []
        
        num_segments = total_frames // self.seq_len
        
        logging.debug(f"Video: {metadata['filename']} | Total Frames: {total_frames} | Segments: {num_segments}")

        for i in range(num_segments):
            start_frame = i * self.seq_len
            end_frame = start_frame + self.seq_len
            
            # The 'frames' field is the length of the segment (which is self.seq_len)
            segment_data = {
                'root': metadata['root'],
                'class': metadata['class'],
                'name': metadata['name'],
                'filename': metadata['filename'],
                'frames': total_frames,
                'start_frame': start_frame,
                'end_frame': end_frame
            }
            segments.append(segment_data)

        # Handle the remaining frames if necessary (optional: only full sequences requested by prompt)
        # if total_frames % self.seq_len != 0:
        #     # Logic to include the last partial segment
        #     pass 
            
        return segments

    def process_videos(self) -> pd.DataFrame:
        """
        Traverses the input directory, processes all videos, and collects segment data.

        Returns:
            A pandas DataFrame containing all extracted segment information.
        """
        video_files = list(self.input_dir.rglob('*.mp4')) + list(self.input_dir.rglob('*.avi'))
        logging.info(f"Found {len(video_files)} video files to process.")
        
        self.results = []

        for video_path in tqdm(video_files, desc="Processing videos"):
            try:
                metadata = self._extract_metadata(video_path)
                if metadata:
                    segments = self._calculate_segments(metadata)
                    self.results.extend(segments)
                    # logging.info(f"Processed: {video_path.name}. Generated {len(segments)} segments.")
            except Exception as e:
                logging.error(f"Error processing video {video_path.name}: {e}")

        # Convert the collected data to a professional DataFrame
        df = pd.DataFrame(self.results)
        return df

def main():
    """
    Main function to parse command-line arguments and run the data extraction.
    python video_splitter_extractor.py --input_dir ~/01.data/videos --seq_len 100
    """
    parser = argparse.ArgumentParser(
        description="Extracts metadata and calculates frame segments for videos.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--input_dir', 
        type=str, 
        required=True, 
        help="Root directory containing the video class subfolders (e.g., ~/01.data/videos)"
    )
    parser.add_argument(
        '--seq_len', 
        type=int, 
        default=100, 
        help="Fixed sequence length (in frames) for video segmentation. Default: 100"
    )

    args = parser.parse_args()

    try:
        # Ensure pandas and cv2 are available before proceeding
        try:
            import pandas as pd
        except ImportError:
            logging.error("pandas is required. Please install it: pip install pandas")
            return
        
        extractor = VideoDataExtractor(
            input_dir=args.input_dir,
            seq_len=args.seq_len
        )
        
        result_df = extractor.process_videos()
        
        # Save results to a file for professional output
        output_file = Path(args.input_dir).expanduser().parent / "video_segment_metadata.csv"
        result_df.to_csv(output_file, index=False)
        
        logging.info(f"\n--- Processing Complete ---")
        logging.info(f"Total segments generated: {len(result_df)}")
        logging.info(f"Results saved to: {output_file}")
        
    except FileNotFoundError as e:
        logging.error(f"Error: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    # Ensure necessary libraries are installed
    try:
        import numpy as np # Used internally by cv2/pandas
        import pandas as pd
        import cv2
    except ImportError:
        logging.error("Required libraries (numpy, pandas, opencv-python) are missing. Please install them: pip install numpy pandas opencv-python")
    
    main()