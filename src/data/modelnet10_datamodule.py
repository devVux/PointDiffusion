import os
import urllib.request
import zipfile
from typing import Any, Dict, Optional, Tuple
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split

URL = "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
CLASSES = [
    "bathtub", "bed", "chair", "desk", "dresser",
    "monitor", "night_stand", "sofa", "table", "toilet",
]


def read_off(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, "r") as f:
        header = f.readline().strip()
        rest = header[3:].strip()
        if rest:
            n_verts, n_faces = map(int, rest.split()[:2])
        else:
            n_verts, n_faces = map(int, f.readline().split()[:2])
        verts = np.array(
            [list(map(float, f.readline().split()[:3]))
             for _ in range(n_verts)],
            dtype=np.float32,
        )
        faces = []
        for _ in range(n_faces):
            idx = list(map(int, f.readline().split()))[1:]
            for i in range(1, len(idx) - 1):
                faces.append([idx[0], idx[i], idx[i + 1]])
    return verts, np.array(faces, dtype=np.int64)


def sample_surface(
    verts: np.ndarray, faces: np.ndarray, num_points: int, rng: np.random.Generator
) -> np.ndarray:
    tri = verts[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    probs = areas / areas.sum()
    chosen = rng.choice(len(faces), size=num_points, p=probs)
    u = rng.random((num_points, 2)).astype(np.float32)
    flip = u.sum(1) > 1
    u[flip] = 1 - u[flip]
    t = tri[chosen]
    pts = t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + \
        u[:, 1:] * (t[:, 2] - t[:, 0])
    pts = pts - pts.mean(0)
    return pts / np.linalg.norm(pts, axis=1).max()


def process_file(job):
    path, num_points, seed = job
    rng = np.random.default_rng(seed)
    with open(path) as f:
        header = f.readline().strip()
        if header == "OFF":
            n_verts, n_faces, _ = map(int, f.readline().split())
        else:
            n_verts, n_faces, _ = map(int, header[3:].split())
        verts = np.array([f.readline().split()
                         for _ in range(n_verts)], dtype=np.float64)
        faces = []
        for _ in range(n_faces):
            parts = list(map(int, f.readline().split()))
            k = parts[0]
            for i in range(1, k - 1):
                faces.append((parts[1], parts[1 + i], parts[2 + i]))
    faces = np.array(faces, dtype=np.int64)

    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(faces), size=num_points, p=areas / areas.sum())
    r1 = np.sqrt(rng.random((num_points, 1)))
    r2 = rng.random((num_points, 1))
    pts = (1 - r1) * a[idx] + r1 * (1 - r2) * b[idx] + r1 * r2 * c[idx]

    pts -= pts.mean(axis=0)
    pts /= np.linalg.norm(pts, axis=1).max()
    return pts.astype(np.float32)


class ModelNet10(Dataset):

    def __init__(
        self,
        data_dir: str,
        train: bool = True,
        num_points: int = 1024,
        download: bool = False,
        seed: int = 42,
    ) -> None:
        self.root = os.path.join(data_dir, "ModelNet10")
        self.processed = os.path.join(data_dir, f"modelnet10_{num_points}.pt")
        self.num_points = num_points
        self.seed = seed

        if download:
            self._download(data_dir)
        if not os.path.exists(self.processed):
            self._process()

        data = torch.load(self.processed)
        key = "train" if train else "test"
        self.points, self.labels = data[key]

    def _download(self, data_dir: str) -> None:
        if os.path.isdir(self.root):
            return
        os.makedirs(data_dir, exist_ok=True)
        zip_path = os.path.join(data_dir, "ModelNet10.zip")
        with tqdm(unit="B", unit_scale=True, unit_divisor=1024, desc="Downloading") as bar:

            def hook(blocks: int, block_size: int, total: int) -> None:
                if total > 0:
                    bar.total = total
                bar.update(blocks * block_size - bar.n)

            urllib.request.urlretrieve(URL, zip_path, reporthook=hook)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_dir)
        os.remove(zip_path)

    def _process(self) -> None:
        out = {}
        for split_id, split in enumerate(("train", "test")):
            jobs, labels = [], []
            for label, cls in enumerate(CLASSES):
                folder = os.path.join(self.root, cls, split)
                for name in sorted(os.listdir(folder)):
                    if name.endswith(".off"):
                        seed = (self.seed, split_id, len(jobs))
                        jobs.append(
                            (os.path.join(folder, name), self.num_points, seed))
                        labels.append(label)
            with ProcessPoolExecutor() as ex:
                pts = list(
                    tqdm(
                        ex.map(process_file, jobs, chunksize=16),
                        total=len(jobs),
                        desc=f"Processing {split}",
                    )
                )
            out[split] = (
                torch.from_numpy(np.stack(pts)).float(),
                torch.tensor(labels, dtype=torch.long),
            )
        torch.save(out, self.processed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.points[idx], self.labels[idx]


class ModelNet10DataModule(LightningDataModule):

    def __init__(
        self,
        data_dir: str = "data/",
        train_val_test_split: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        num_classes: int = 10,
        num_points: int = 1024,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        return len(CLASSES)

    def prepare_data(self) -> None:
        ModelNet10(
            self.hparams.data_dir,
            train=True,
            num_points=self.hparams.num_points,
            download=True
        )

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        if not self.data_train and not self.data_val and not self.data_test:
            trainval = ModelNet10(
                self.hparams.data_dir, train=True, num_points=self.hparams.num_points
            )

            n = len(trainval)
            s = sum(self.hparams.train_val_test_split[:2])
            n_train = int(self.hparams.train_val_test_split[0] / s * n)
            self.data_train, self.data_val = random_split(
                dataset=trainval,
                lengths=[n_train, n - n_train],
                generator=torch.Generator().manual_seed(42),
            )

            self.data_test = ModelNet10(
                self.hparams.data_dir, train=False, num_points=self.hparams.num_points
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass


if __name__ == "__main__":
    a = ModelNet10DataModule()
    a.setup()
    a.train_dataloader()
