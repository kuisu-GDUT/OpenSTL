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
    def __init__(self, input_dir: str, output_dir: str, seq_len: int, split_ratio: str):
        """
        Initializes the extractor.

        Args:
            input_dir: The root directory containing video subfolders (classes).
            seq_len: The fixed length (in frames) for video segmentation.
        """
        self.input_dir = Path(input_dir).expanduser()
        self.output_dir = Path(output_dir).expanduser()
        self.seq_len = seq_len
        self.split_ratio = self._parse_split_ratio(split_ratio)
        self.results = []
        self.results_split = []
        
        if not self.input_dir.is_dir():
            logging.error(f"Input directory not found: {self.input_dir}")
            raise FileNotFoundError(f"Input directory not found: {self.input_dir}")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Initialized VideoSegmentSplitter.")
        logging.info(f"Input Dir: {self.input_dir}")
        logging.info(f"Output Dir: {self.output_dir}")
        logging.info(f"Segmentation Length: {self.seq_len} frames.")
        logging.info(f"Split Ratio (Train:Val:Test): {split_ratio}")

    def _parse_split_ratio(self, ratio_str: str) -> tuple[float, float, float]:
        """Parses the 'T:V:E' string into normalized float ratios."""
        try:
            parts = [int(p) for p in ratio_str.split(':')]
            if len(parts) != 3 or any(p < 0 for p in parts):
                raise ValueError
            total = sum(parts)
            return parts[0] / total, parts[1] / total, parts[2] / total
        except (ValueError, IndexError):
            logging.error(f"Invalid split ratio format: {ratio_str}. Must be 'T:V:E' (e.g., '8:1:1'). Using default 80:10:10.")
            return 0.8, 0.1, 0.1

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

    def _calculate_segments(self, metadata: dict) -> tuple[list, dict]:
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
        sample_info = {
                'root': metadata['root'],
                'class': metadata['class'],
                'name': metadata['name'],
                'filename': metadata['filename'],
                'frames': total_frames,
                'start_frame': 0,
                'end_frame': total_frames
            }
        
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
            
        return segments, sample_info
    
    def _parse_split_ratio(self, ratio_str: str) -> tuple[float, float, float]:
        """Parses the 'T:V:E' string into normalized float ratios."""
        try:
            parts = [int(p) for p in ratio_str.split(':')]
            if len(parts) != 3 or any(p < 0 for p in parts):
                raise ValueError
            total = sum(parts)
            return parts[0] / total, parts[1] / total, parts[2] / total
        except (ValueError, IndexError):
            logging.error(f"Invalid split ratio format: {ratio_str}. Must be 'T:V:E' (e.g., '8:1:1'). Using default 80:10:10.")
            return 0.8, 0.1, 0.1
    
    def _save_split_csv(self, df: pd.DataFrame, name: str):
        """Saves a dataframe to the specified output directory."""
        if df.empty:
            logging.warning(f"Skipping saving '{name}.csv' as the DataFrame is empty.")
            return
            
        output_path = self.output_dir / f"{name}.csv"
        df.to_csv(output_path, index=False)
        logging.info(f"Saved {name} set ({len(df)} segments) to: {output_path}")
        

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
                    segments, sample_info = self._calculate_segments(metadata)
                    self.results.append(sample_info)
                    self.results_split.extend(segments)
                    logging.debug(f"Processed: {video_path.name}. Generated {len(segments)} segments.")
            except Exception as e:
                logging.error(f"Error processing video {video_path.name}: {e}")

        # Convert the collected data to a professional DataFrame
        df = pd.DataFrame(self.results)
        self._save_split_csv(df, "embryo_vedio_all_info")
        self._split_data(pd.DataFrame(self.results_split))
        return df
    
    def _split_data(self, df_split_all: pd.DataFrame):
        """
        Splits the collected segment data into training, validation, and test sets.

        Args:
            ratio_str: A string representing the split ratio in the format 'T:V:E'.
        """
        if not self.results_split:
            logging.warning("No segment data available to split.")
            return
        train_ratio, val_ratio, test_ratio = self.split_ratio
        
        # Shuffle the DataFrame for randomness
        df_split_all = df_split_all.sample(frac=1, random_state=42).reset_index(drop=True)
        
        total_segments = len(df_split_all)
        train_end = math.floor(total_segments * train_ratio)
        val_end = train_end + math.floor(total_segments * val_ratio)
        
        df_train = df_split_all.iloc[:train_end]
        df_val = df_split_all.iloc[train_end:val_end]
        df_test = df_split_all.iloc[val_end:]
        
        logging.info(f"Data split into Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)} segments.")
        
        # Save to CSV files
        self._save_split_csv(df_train, "train")
        self._save_split_csv(df_val, "val")
        self._save_split_csv(df_test, "test")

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
        '--output_dir', 
        type=str, 
        default=True, # Default to 'annotation' in current dir
        help="Directory to save the output CSV annotation files. Default: current_dir/annotation"
    )
    parser.add_argument(
        '--seq_len', 
        type=int, 
        default=100, 
        help="Fixed sequence length (in frames) for video segmentation. Default: 100"
    )
    parser.add_argument(
        '--split', 
        type=str, 
        default='8:1:1', 
        help="Train:Validation:Test ratio (e.g., '8:1:1'). Default: '8:1:1'"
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
            output_dir=args.output_dir,
            split_ratio=args.split,
            seq_len=args.seq_len
        )
        
        result_df = extractor.process_videos()
        
        
        logging.info(f"\n--- Processing Complete ---")
        logging.info(f"Total segments generated: {len(result_df)}")
        logging.info(f"Results saved to: {args.output_dir}")
        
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