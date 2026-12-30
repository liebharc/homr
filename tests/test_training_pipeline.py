# ruff: noqa: S101

"""The training sees varied images which still show what their labels say."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import albumentations as A
import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from homr.staff_dewarping import warp_image_array_randomly2
from homr.type_definitions import NDArray
from training.architecture.segmentation.model import create_segnet  # type: ignore
from training.omr_datasets import convert_lieder
from training.segmentation import train as segmentation
from training.segmentation.dense_dataset_definitions import (
    CLASS_CHANNEL_MAP,
)
from training.segmentation.dense_dataset_definitions import (
    DENSE_DATASET_DEFINITIONS as DEF,
)
from training.staff_relations.render_parts import style_with_start_bar_line
from training.transformer import data_loader, image_utils


def test_musescore_gets_the_font_as_an_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MuseScore ignores a style inside the job file, so all images had the same font."""
    monkeypatch.chdir(tmp_path)
    calls = []

    def run(command: list[str], **_: Any) -> SimpleNamespace:
        jobs = json.loads(Path(command[command.index("-j") + 1]).read_text())
        calls.append((command[command.index("-S") + 1], [job["in"] for job in jobs]))
        return SimpleNamespace(returncode=0)

    jobs = [(style, {"in": name, "out": ""}) for name, style in zip("abc", "xyx", strict=True)]
    with mock.patch("subprocess.run", side_effect=run):
        convert_lieder._run_musescore(jobs)
    assert calls == [("x", ["a", "c"]), ("y", ["b"])]


def test_style_with_start_bar_line(tmp_path: Path) -> None:
    style = tmp_path / "Leland.mss"
    style.write_text("<museScore><Style>\n  </Style></museScore>")
    content = Path(style_with_start_bar_line(str(style), tmp_path)).read_text()
    assert "<startBarlineSingle>1</startBarlineSingle>" in content


def _ink(image: NDArray) -> int:
    return int((image[..., 0] < 128).sum())


def test_warping_keeps_the_ink_of_grandstaff_images() -> None:
    image = np.full((200, 1000, 3), 255, np.uint8)
    image[:8, 20:980:40] = 0  # notes at the upper and lower edge
    image[-8:, 20:980:40] = 0
    padded = image_utils.add_white_margin(image)
    assert _ink(padded) == _ink(image)
    for seed in range(20):
        np.random.seed(seed)
        warped = warp_image_array_randomly2(padded)
        assert (warped[[0, -1]] == 255).all()
        assert _ink(warped) > 0.8 * _ink(image)


@pytest.mark.parametrize(
    ("folder", "height"), [("datasets/grandstaff/flat/a", 160), ("datasets/other", 100)]
)
def test_only_grandstaff_images_get_a_margin(
    folder: str, height: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_loader, "git_root", str(tmp_path))
    (tmp_path / folder).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / folder / "x.png"), np.full((100, 300, 3), 255, np.uint8))
    loader = data_loader.DataLoader([f"{folder}/x.png,x.tokens"], mock.Mock())
    with mock.patch.object(data_loader, "distort_image", side_effect=lambda i, **_: i) as distort:
        loader._prepare_image(0)
    assert distort.call_args.args[0].shape[0] == height


@pytest.mark.parametrize(
    "transform",
    [image_utils._make_geometric_transforms(True), image_utils._get_native_transforms()],
)
def test_occlusions_are_lower_than_a_notehead(transform: A.Compose) -> None:
    dropout = next(t for t in transform.transforms if isinstance(t, A.CoarseDropout))
    assert max(dropout.hole_height_range) <= 8


def test_staff_lines_do_not_cut_the_stems_of_the_segmentation_labels(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "segmentation").mkdir()
    mask = np.zeros((100, 200), np.uint8)
    mask[20:80:12, :] = DEF.STAFF[0]
    mask[15:75, 100:103] = DEF.STEM[0]
    path = tmp_path / "images" / "a.png"
    Image.fromarray(mask).save(tmp_path / "segmentation" / "a_seg.png")
    image = np.full((100, 200, 3), 255, np.uint8)
    dataset = segmentation.D2DenseDataset([])
    label = dataset._build_label(image, str(path))
    assert (label[15:75, 100:103] == CLASS_CHANNEL_MAP[DEF.STEM[0]]).all()
    # The staff lines are still drawn thicker
    assert (label[19:22, 50] == CLASS_CHANNEL_MAP[DEF.STAFF[0]]).all()


def test_segmentation_worker_makes_its_own_augmentation() -> None:
    dataset = segmentation.D2DenseDataset([], augmentation="from the main process")
    info = SimpleNamespace(dataset=dataset)
    with mock.patch.object(torch.utils.data, "get_worker_info", return_value=info):
        segmentation._make_augmentation_in_worker(0)
    assert isinstance(dataset.augmentation, A.Compose)


def test_segmentation_learning_rate_only_falls() -> None:
    model = create_segnet(skip_weights_download=True)
    model._trainer = SimpleNamespace(estimated_stepping_batches=300)
    configured = model.configure_optimizers()
    optimizer, scheduler = configured["optimizer"], configured["lr_scheduler"]["scheduler"]
    rates = []
    for _ in range(300):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates == sorted(rates, reverse=True)
    assert rates[-1] == pytest.approx(1e-5)


def test_segmentation_input_is_normalized_to_the_range_of_imagenet() -> None:
    model = create_segnet(skip_weights_download=True)
    with mock.patch.object(model, "model", torch.nn.Identity()):
        white = model(torch.full((1, 3, 2, 2), 255, dtype=torch.uint8))
    assert 2 < float(white.min()) <= float(white.max()) < 3
