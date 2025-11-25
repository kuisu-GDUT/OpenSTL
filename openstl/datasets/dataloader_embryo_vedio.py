import os
from pathlib import Path
import numpy as np
import warnings
import logging

from torch.utils.data import Dataset
from tqdm import tqdm
import pandas as pd
from openstl.datasets.pipelines.transforms import (
    Compose,
    CenterCrop,
    ClipToTensor,
    Resize,
    Normalize,
    RandomRotation,
)
from openstl.datasets.utils import create_loader
from openstl.utils import show_video_line

try:
    from decord import VideoReader, cpu
except ImportError:
    VideoReader, cpu = None, None


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def int_to_str(num, str_len=6):
    assert isinstance(num, (int, str))
    num = str(num)
    str_num = (str_len - len(num)) * "0" + num
    return str_num


class RandomRotate90:
    """随机旋转90°的倍数"""

    def __init__(self, p=1):
        self.p = p

    def __call__(self, clip):
        if np.random.random() < self.p:
            k = np.random.randint(1, 4)  # 1, 2, 3 对应 90°, 180°, 270°
            rotated_clip = [np.rot90(img, k) for img in clip]
            return rotated_clip
        return clip


class EmbryoVedioDataset(Dataset):
    """copy from Video Classification Kinetics Dataset
        <https://arxiv.org/abs/1705.06950>`_

    Args:
        data_root (str): Path to the dataset.
        list_path (str): Path to the txt list file.
        image_size (int: The target resolution of Human3.6M images.
        pre_seq_length (int): The input sequence length.
        aft_seq_length (int): The output sequence length for prediction.
        frame_sample_rate (int): Sampling step in the time dimension (defaults to 2).
        use_augment (bool): Whether to use augmentations (defaults to False).
    """

    def __init__(
        self,
        data_root,
        list_path,
        image_size=256,
        pre_seq_length=4,
        aft_seq_length=4,
        frame_sample_rate=2,
        keep_aspect_ratio=False,
        num_segment=1,
        use_augment=False,
        data_name="embryo_vedio",
    ):
        super(EmbryoVedioDataset, self).__init__()
        self.data_root = data_root
        self.image_size = image_size
        self.pre_seq_length = pre_seq_length
        self.aft_seq_length = aft_seq_length
        self.seq_length = pre_seq_length + aft_seq_length
        self.use_augment = use_augment
        self.data_name = data_name
        self.input_shape = (self.seq_length, self.image_size, self.image_size, 3)

        self.frame_sample_rate = frame_sample_rate
        self.keep_aspect_ratio = keep_aspect_ratio
        self.num_segment = num_segment
        self.file_list = None
        self.start_grame_list = None
        self.frames_list = None
        self.load_csv(list_path=list_path)

        self.data_transform = Compose(
            [
                Resize(image_size, interpolation="bilinear"),
                RandomRotate90(0.75),
                CenterCrop(size=(image_size, image_size)),
                ClipToTensor(),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

        self.mean = None
        self.std = None

    def load_csv(self, list_path: str):
        """load data frame"""
        assert list_path.endswith("csv")
        self.mode = os.path.basename(list_path).split(".")[0].lower()
        assert self.mode in ["train", "val", "test", "test_sample"]

        df_file = pd.read_csv(list_path, delimiter=",")
        df_file["file_path"] = df_file.apply(
            lambda row: os.path.join(row["root"], row["filename"]), axis=1
        )
        self.file_list = list(df_file["file_path"])
        self.start_frame_list = list(df_file["start_frame"])
        self.frames_list = list(df_file["frames"])
        assert len(self.file_list) == len(
            self.start_frame_list
        ), "file_list and label_list should have the same length."
        # self.label_array = list(file_list.values[1:, 0])

    def loadvideo_decord(self, sample, start_frame: int, frames: int):
        """Load video content using Decord"""
        fname = sample

        if not (os.path.exists(fname)):
            return []

        # avoid hanging issue
        if os.path.getsize(fname) < 1 * 1024:
            print("SKIP: ", fname, " - ", os.path.getsize(fname))
            return []
        try:
            if self.keep_aspect_ratio:
                vr = VideoReader(fname, num_threads=1, ctx=cpu(0))
            else:
                vr = VideoReader(
                    fname,
                    width=self.image_size,
                    height=self.image_size,
                    num_threads=1,
                    ctx=cpu(0),
                )
        except:
            print("video cannot be loaded by decord: ", fname)
            return []

        # if self.mode == 'test':
        #     all_index = [x for x in range(0, len(vr), self.frame_sample_rate)]
        #     while len(all_index) < self.seq_length:
        #         all_index.append(all_index[-1])
        #     vr.seek(0)
        #     buffer = vr.get_batch(all_index).asnumpy()
        #     return buffer

        # handle temporal segments
        converted_len = int(self.seq_length * self.frame_sample_rate)
        if start_frame + converted_len > frames:
            if frames - converted_len >= 0:
                start_frame = frames - converted_len
            else:
                start_frame = 0
                converted_len = frames
        # seg_len = len(vr) // self.num_segment

        all_index = []
        # for i in range(self.num_segment):
        #     # TODO: 随机采样固定长度
        #     if seg_len <= converted_len:
        #         index = np.linspace(0, seg_len, num=seg_len // self.frame_sample_rate)
        #         index = np.concatenate((index, np.ones(
        #             self.seq_length - seg_len // self.frame_sample_rate) * seg_len))
        #         index = np.clip(index, 0, seg_len - 1).astype(np.int64)
        #     else:
        #         end_idx = np.random.randint(converted_len, seg_len)
        #         str_idx = end_idx - converted_len
        #         index = np.linspace(str_idx, end_idx, num=self.seq_length)
        #         index = np.clip(index, str_idx, end_idx - 1).astype(np.int64)
        #     index = index + i*seg_len
        #     all_index.extend(list(index))
        all_index = list(
            range(start_frame, start_frame + converted_len, self.frame_sample_rate)
        )

        vr.seek(0)
        buffer = vr.get_batch(all_index).asnumpy()

        return buffer

    def _augment_seq(self, buffer):
        """Augmentations for video"""
        raise NotImplementedError

    def __len__(self):
        return len(self.file_list)

    def show_vedio(self, buffer, out_path=None):
        """Visualize a sequence of video frames."""

        example_idx = 0
        buffer = buffer.transpose((0, 3, 1, 2))  # (T, H, W, C) -> (T, C, H, W)
        show_video_line(
            buffer,
            ncols=self.seq_length,
            vmax=0.6,
            cbar=False,
            out_path=out_path,
            format="png",
            use_rgb=True,
        )

    def __getitem__(self, idx):
        sample = self.file_list[idx]
        start_frame = self.start_frame_list[idx]
        frames = self.frames_list[idx]
        buffer = self.loadvideo_decord(sample, start_frame=start_frame, frames=frames)
        # self.show_vedio(buffer, out_path=f'/home/sukui/99.tmp/embryo/{os.path.basename(sample)}_{self.mode}.png')
        if len(buffer) == 0:
            while len(buffer) == 0:
                warnings.warn(
                    "video {} not correctly loaded during {}ing".format(
                        sample, self.mode
                    )
                )
                index = np.random.randint(self.__len__())
                sample = self.file_list[index]
                buffer = self.loadvideo_decord(sample)

        # augmentation
        if self.use_augment:
            buffer = self._augment_seq(buffer)

        # transform
        buffer = self.data_transform(buffer).permute(
            1, 0, 2, 3
        )  # (C, T, H, W) -> (T, C, H, W)
        data = buffer[: self.pre_seq_length, ...]
        labels = buffer[-self.aft_seq_length :, ...]
        # if self.mode == 'test':
        #     return data

        return data, labels


class EmbryoVedioDataset2(EmbryoVedioDataset):

    def __init__(
        self,
        data_root,
        list_path,
        image_size=256,
        pre_seq_length=4,
        aft_seq_length=4,
        frame_sample_rate=2,
        keep_aspect_ratio=False,
        num_segment=1,
        use_augment=False,
        data_name="embryo_vedio",
    ):
        self.pre_max = 360
        self.after_min = 600

        super().__init__(
            data_root,
            list_path,
            image_size,
            pre_seq_length,
            aft_seq_length,
            frame_sample_rate,
            keep_aspect_ratio,
            num_segment,
            use_augment,
            data_name,
        )

    def load_csv(self, list_path):
        """load data frame"""
        assert list_path.endswith("csv")
        self.mode = os.path.basename(list_path).split(".")[0].lower()
        assert self.mode in ["train", "val", "test", "test_sample"]

        check_after_min = self.after_min + self.aft_seq_length * 2
        df_file = pd.read_csv(list_path, delimiter=",")
        logger.info(f"load {df_file.shape} sample")
        df_file = df_file[df_file["frames"] > check_after_min]
        logger.info(f"reload {df_file.shape} sample")
        df_file["file_path"] = df_file.apply(
            lambda row: os.path.join(row["root"], row["filename"]), axis=1
        )
        self.file_list = list(df_file["file_path"])
        self.start_frame_list = list(df_file["start_frame"])
        self.frames_list = list(df_file["frames"])
        assert len(self.file_list) == len(
            self.start_frame_list
        ), "file_list and label_list should have the same length."

    def loadvideo_decord(self, sample, frames: int, pre_max=300, after_min=500):
        """Load video content using Decord"""
        fname_file = sample
        frames = min(frames, after_min + 200)
        if not (os.path.exists(fname_file)):
            return []

        # avoid hanging issue
        if os.path.getsize(fname_file) < 1 * 1024:
            print("SKIP: ", fname_file, " - ", os.path.getsize(fname_file))
            return []
        try:
            if self.keep_aspect_ratio:
                vr = VideoReader(fname_file, num_threads=1, ctx=cpu(0))
            else:
                vr = VideoReader(
                    fname_file,
                    width=self.image_size,
                    height=self.image_size,
                    num_threads=1,
                    ctx=cpu(0),
                )
        except:
            print("video cannot be loaded by decord: ", fname_file)
            return []

        # handle temporal segments
        # converted_len = int(self.seq_length * self.frame_sample_rate)
        # if start_frame + converted_len > frames:
        #     if frames - converted_len >= 0:
        #         start_frame = frames - converted_len
        #     else:
        #         start_frame = 0
        #         converted_len = frames

        all_index = []

        # TODO: 随机采样固定长度
        interval_frame_X = pre_max // self.pre_seq_length
        start_idx = np.random.randint(0, interval_frame_X // 2)
        index_X = np.linspace(
            start_idx, pre_max - interval_frame_X, num=self.pre_seq_length
        )
        index_X += np.random.randint(0, interval_frame_X // 2, size=len(index_X))
        index_X = np.clip(index_X, 0, pre_max - 1).astype(np.int64)
        all_index.extend(list(index_X))

        interval_frame_Y = (frames - after_min) // self.aft_seq_length
        index_Y = np.linspace(after_min, frames - 1, num=self.aft_seq_length)
        index_Y += np.random.randint(0, interval_frame_Y, size=len(index_Y))
        index_Y = np.clip(index_Y, after_min, frames - 1).astype(np.int64)
        all_index.extend(list(index_Y))
        # all_index = list(range(start_frame, start_frame+converted_len, self.frame_sample_rate))

        vr.seek(0)
        buffer = vr.get_batch(all_index).asnumpy()

        return buffer

    def loadvideo_decord_fixed(self, sample, frames: int, pre_max=300, after_min=500):
        """Load video content using Decord"""
        fname_file = sample
        frames = min(frames, after_min + 200)
        if not (os.path.exists(fname_file)):
            return []

        # avoid hanging issue
        if os.path.getsize(fname_file) < 1 * 1024:
            print("SKIP: ", fname_file, " - ", os.path.getsize(fname_file))
            return []
        try:
            if self.keep_aspect_ratio:
                vr = VideoReader(fname_file, num_threads=1, ctx=cpu(0))
            else:
                vr = VideoReader(
                    fname_file,
                    width=self.image_size,
                    height=self.image_size,
                    num_threads=1,
                    ctx=cpu(0),
                )
        except:
            print("video cannot be loaded by decord: ", fname_file)
            return []

        # handle temporal segments
        # converted_len = int(self.seq_length * self.frame_sample_rate)
        # if start_frame + converted_len > frames:
        #     if frames - converted_len >= 0:
        #         start_frame = frames - converted_len
        #     else:
        #         start_frame = 0
        #         converted_len = frames

        all_index = []

        # TODO: 随机采样固定长度
        interval_frame_X = pre_max // self.pre_seq_length
        start_idx = np.random.randint(0, interval_frame_X // 2)
        index_X = np.linspace(
            start_idx, pre_max - interval_frame_X, num=self.pre_seq_length
        )
        index_X += np.random.randint(0, interval_frame_X // 2, size=len(index_X))
        index_X = np.clip(index_X, 0, pre_max - 1).astype(np.int64)
        all_index.extend(list(index_X))

        # interval_frame_Y = (frames - after_min)//self.aft_seq_length
        index_Y = np.array([600, 600 + interval_frame_X])
        # index_Y += np.random.randint(0, interval_frame_Y, size=len(index_Y))
        index_Y = np.clip(index_Y, after_min, frames - 1).astype(np.int64)
        all_index.extend(list(index_Y))
        # all_index = list(range(start_frame, start_frame+converted_len, self.frame_sample_rate))

        vr.seek(0)
        buffer = vr.get_batch(all_index).asnumpy()

        return buffer

    def __getitem__(self, idx):
        sample = self.file_list[idx]
        # start_frame = self.start_frame_list[idx]
        frames = self.frames_list[idx]
        buffer = self.loadvideo_decord_fixed(
            sample, frames=frames, pre_max=self.pre_max, after_min=self.after_min
        )
        # self.show_vedio(buffer, out_path=f'/home/sukui/99.tmp/embryo/{os.path.basename(sample)}_{self.mode}.png')
        if len(buffer) == 0:
            while len(buffer) == 0:
                warnings.warn(
                    "video {} not correctly loaded during {}ing".format(
                        sample, self.mode
                    )
                )
                index = np.random.randint(self.__len__())
                sample = self.file_list[index]
                buffer = self.loadvideo_decord_fixed(sample)

        # augmentation
        if self.use_augment:
            buffer = self._augment_seq(buffer)

        # transform
        buffer = self.data_transform(buffer).permute(
            1, 0, 2, 3
        )  # (C, T, H, W) -> (T, C, H, W)
        data = buffer[: self.pre_seq_length, ...]
        labels = buffer[-self.aft_seq_length :, ...]
        # if self.mode == 'test':
        #     return data

        return data, labels


def load_data(
    batch_size,
    val_batch_size,
    data_root,
    num_workers=4,
    data_name="embryo_vedio_anno",
    pre_seq_length=4,
    aft_seq_length=4,
    in_shape=[4, 3, 256, 256],
    distributed=False,
    use_augment=False,
    use_prefetcher=False,
    drop_last=False,
    frame_sample_rate=10,
):

    assert data_name in ["embryo_vedio_anno"]
    data_root = os.path.join(data_root, data_name)
    image_size = in_shape[-1] if in_shape is not None else 256
    train_set = EmbryoVedioDataset2(
        data_root,
        os.path.join(data_root, "F0/train.csv"),
        image_size,
        pre_seq_length=pre_seq_length,
        aft_seq_length=aft_seq_length,
        frame_sample_rate=frame_sample_rate,
        keep_aspect_ratio=True,
        use_augment=use_augment,
    )
    val_set = EmbryoVedioDataset2(
        data_root,
        os.path.join(data_root, "F0/val.csv"),
        image_size,
        pre_seq_length=pre_seq_length,
        aft_seq_length=aft_seq_length,
        frame_sample_rate=frame_sample_rate,
        keep_aspect_ratio=True,
        use_augment=False,
    )
    test_set = EmbryoVedioDataset2(
        data_root,
        os.path.join(data_root, "F0/test_sample.csv"),
        image_size,
        pre_seq_length=pre_seq_length,
        aft_seq_length=aft_seq_length,
        frame_sample_rate=frame_sample_rate,
        keep_aspect_ratio=True,
        use_augment=False,
    )
    dataloader_train = create_loader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        is_training=True,
        pin_memory=True,
        drop_last=True,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher,
    )
    dataloader_test = create_loader(
        test_set,
        batch_size=val_batch_size,
        shuffle=False,
        is_training=False,
        pin_memory=True,
        drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher,
    )
    dataloader_val = create_loader(
        val_set,
        batch_size=val_batch_size,
        shuffle=False,
        is_training=False,
        pin_memory=True,
        drop_last=drop_last,
        num_workers=num_workers,
        distributed=distributed,
        use_prefetcher=use_prefetcher,
    )

    return dataloader_train, dataloader_val, dataloader_test


if __name__ == "__main__":

    dataloader_train, _, dataloader_test = load_data(
        batch_size=8,
        val_batch_size=8,
        data_root="/home/sukui/01.data/02.embryo_images/",
        data_name="embryo_vedio_anno",
        num_workers=2,
        pre_seq_length=4,
        aft_seq_length=4,
        use_prefetcher=True,
        distributed=False,
        frame_sample_rate=40,
    )

    print(len(dataloader_train), len(dataloader_test))
    for item in dataloader_train:
        print(item[0].shape, item[1].shape)
        break
    for item in tqdm(dataloader_test, desc="test"):
        print(item[0].shape, item[1].shape)
        # break
