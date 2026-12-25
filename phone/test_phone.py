"""The phone reader against the training code. Run with: python -m pytest test_phone.py (PyTorch environment, data zip, no GPU)."""
import os, sys

import numpy as np
import pytest
import torch
from PIL import Image

from read_plate import TEMPERATURE, crop, find_disks, read_plate, read_zone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, "..", "radius"), os.path.join(HERE, "..", "detect")]
from data import DISK_R, MM, Zones
from model import read
from plates import Plates
from targets import readouts

plates, zones = Plates("val", "cpu", 2), Zones("val", "cpu", 2)
photo = plates.photos[0].numpy()


def test_same_pixels_as_in_training():
    theirs = plates.batch(torch.tensor([0]), 640)[0][0].permute(1, 2, 0).numpy()
    assert np.abs(crop(photo, 512, 512, 1.6, 640) - theirs).max() < 1e-3
    for i in range(3):
        x, y, disk = (v[i].item() for v in (zones.x, zones.y, zones.disk))
        theirs = zones.crops(torch.tensor([i]))[0][0].permute(1, 2, 0).numpy()
        assert np.abs(crop(photo, x, y, disk / DISK_R, 256) - theirs).max() < 2e-3


def test_same_dish_and_disks_as_in_training():
    out = torch.rand(300, 8, generator=torch.Generator().manual_seed(0))
    out[:, :2] *= 640
    out[:, 2:4] = 30 + 10 * out[:, 2:4]
    out[0] = torch.tensor([320, 320, 600, 600, 1, 0, 0.2, 1])
    (theirs, their_disks), (dish, disks) = read(out, 0.5), find_disks(out.numpy())
    assert np.allclose(dish[:5], theirs[1:]) and dish[5] == (theirs[0] == 1)
    assert len(disks) > 3 and np.allclose(disks, their_disks[:, :3])


def test_zone_reading():
    p = torch.rand(5, 181, generator=torch.Generator().manual_seed(0)).softmax(1)
    for row, r in zip(p.numpy(), readouts(p.log())["median"]):
        assert read_zone(row)[0] == pytest.approx(2 * MM * r.item())
    p = np.zeros(181)
    p[[50, 58, 59]] = 0.6, 0.3, 0.1                                         # 8 bins are 3 mm of diameter
    assert read_zone(p) == pytest.approx((51 * 2 * MM, 0.9, 0.6))


def test_thresholds():
    def rows(*disks):
        return np.array([[320, 320, 640, 640, 1, 0, 1, 0], *([x, 300, 20, 20, 1, score, 0, 0] for x, score in disks)], float)
    assert len(find_disks(rows((100, 0.45), (200, 0.55)))[1]) == 1
    assert len(find_disks(rows((100, 0.9), (114, 0.8)))[1]) == 1        # 1.4 radii apart: the same disk twice
    assert len(find_disks(rows((100, 0.9), (116, 0.8)))[1]) == 2


def detector_for(shapes):
    """A detector that returns these shapes (x, y, width, height and three class scores) for any photo."""
    return lambda image: np.array([[x, y, w, h, 1, *scores] for x, y, w, h, *scores in shapes], float)


DISK, ROUND = (1, 0, 0), (0, 1, 0)


def test_every_field():
    """A sideways photo of 1536 x 2048 pixels, upright 2048 x 1536: 2 of its pixels per reduced one, 3.2 per detector pixel."""
    pixels = np.zeros((1536, 2048, 3), "uint8")
    y, x = np.mgrid[:1536, :2048] + 0.5
    for cx, cy in ((700, 500), (1300, 500), (1000, 1000)):
        pixels[np.hypot(x - cx, y - cy) < 48] = 255
    photo = Image.fromarray(pixels).transpose(Image.Transpose.ROTATE_90)
    photo.getexif()[0x0112] = 6                                         # "turn clockwise to see it upright"
    # In the detector's input the photo has black bars of 80 pixels above and below. Middle width: 30, a radius of 48.
    shapes = [(320, 320, 400, 300, *ROUND)] + [(cx / 3.2, 80 + cy / 3.2, w, w, *DISK)
                                              for cx, cy, w in ((700, 500, 26), (1300, 500, 30), (1000, 1000, 40))]
    answers = [((79, 0.985), (87, 0.015)), ((79, 0.98), (87, 0.02)), ((79, 0.985), (86, 0.015))]

    def zone_model(image):
        white = image[..., 0] > 0.5
        assert white.sum() == pytest.approx(np.pi * DISK_R ** 2, rel=0.05) and white[128, 128]       # scale and place
        p = np.zeros(181)
        for k, v in answers[len(seen)]:
            p[k] = v
        seen.append(1)
        return p

    seen = []
    result = read_plate(photo, detector_for(shapes), zone_model)
    assert result["dish"] == pytest.approx(dict(x=1024, y=768, width=1280, height=960, score=1, shape="round"))
    assert not result["check_photo"]
    want = [(700, 500, 1, 0.985, False, True), (1300, 500, 1, 0.98, False, True), (1000, 1000, 1, 0.985, False, True)]
    for found, (cx, cy, sure3, sure2, check3, check2) in zip(result["disks"], want, strict=True):
        assert found == pytest.approx(dict(x=cx, y=cy, zone_mm=30, confidence_3mm=sure3, confidence_2mm=sure2,
                                           check_3mm=check3, check_2mm=check2))


@pytest.mark.parametrize("p, checks", [
    ({79: 1}, (False, False)), ({79: 0.98, 85: 0.02}, (False, True)), ({79: 0.98, 100: 0.02}, (True, True)),
    ({79: 0.992, 100: 0.008}, (False, False)), ({79: np.nan}, (True, True))])
def test_zone_checks(p, checks):
    answer = np.zeros(181)
    answer[list(p)] = list(p.values())
    detector = detector_for([(320, 320, 400, 400, *ROUND), (320, 320, 20, 20, *DISK)])
    (found,) = read_plate(Image.new("RGB", (1024, 1024)), detector, lambda image: answer)["disks"]
    assert (found["check_3mm"], found["check_2mm"]) == checks


def test_correction_changes_only_the_confidence():
    logits = 5 * torch.randn(20, 181, generator=torch.Generator().manual_seed(0)).double()
    for plain, soft in zip(logits.softmax(1).numpy(), (logits / TEMPERATURE).softmax(1).numpy()):
        diameter, *sure = read_zone(plain, corrected=True)
        middle = round(diameter / (2 * MM)) - 1
        assert diameter == read_zone(plain)[0]
        assert sure == pytest.approx([soft[max(middle - k, 0):middle + k + 1].sum() for k in (8, 5)])
    answer = np.zeros(181)
    answer[[79, 100]] = 0.992, 0.008                    # 0.992 becomes 0.986
    detector = detector_for([(320, 320, 400, 400, *ROUND), (320, 320, 20, 20, *DISK)])
    for corrected in (False, True):
        (found,) = read_plate(Image.new("RGB", (1024, 1024)), detector, lambda image: answer, corrected)["disks"]
        assert found["check_3mm"] == corrected and found["zone_mm"] == 30


@pytest.mark.parametrize("dish, width, doubt", [
    ((320, 320, 632, 400), 20, False), ((320, 320, 636, 400), 20, True), ((320, 320, 400, 636), 20, True),
    ((320, 320, 400, 400), 14, True), ((320, 320, 400, 400), 16, False), ((320, 320, 400, 400), None, True)])
def test_photo_checks(dish, width, doubt):
    shapes = [(*dish, *ROUND)] + ([(320, 320, width, width, *DISK)] if width else [])
    result = read_plate(Image.new("RGB", (1024, 1024)), detector_for(shapes), lambda image: np.eye(181)[9])
    assert result["check_photo"] == doubt and len(result["disks"]) == bool(width)


def test_small_details_are_averaged_when_shrinking():
    """Black and white stripes of one pixel in a large photo must look grey."""
    stripes = np.zeros((4096, 4096), "uint8")
    stripes[:, ::4] = 255
    detector = lambda image: seen.append(image) or detector_for([(320, 320, 400, 400, *ROUND)])(image)
    seen = []
    read_plate(Image.fromarray(stripes), detector, None)
    assert np.abs(seen[0][5:-5, 5:-5] - 0.25).max() < 0.02


def test_deep_photos_are_refused():
    with pytest.raises(AssertionError):
        read_plate(Image.new("I;16", (1024, 1024)), None, None)
