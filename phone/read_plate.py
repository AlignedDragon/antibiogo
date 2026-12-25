"""Read a photo of a plate with the two TFLite models, as the phone app should: every disk, its zone and what to check.

Example: python read_plate.py ~/antibiogo_models/phone photo.jpg [--corrected]          (prints JSON)
--corrected lowers the confidence, which is a little too high, and so flags more zones. The diameters stay the same.
Needs only NumPy, Pillow and TFLite. Diameters are in mm. Positions are in pixels of the upright photo (after its EXIF
rotation), with (0, 0) at its top left corner, so the centre of the first pixel is (0.5, 0.5).
The whole dish must be in view and should fill the photo. Run both models in 32 bits, on the phone's processor: in 16 bits,
as on its graphics chip, the detector fails on 2 of the 326 validation plates.
"""
import argparse, json, os

import numpy as np
from PIL import Image, ImageOps

SIZE = 1024                         # longer side of the photos the models were trained on
DETECTOR_RES, ZONE_RES = 640, 256   # input widths of the two models
DISK_R = 16                         # disk radius in the zone crops, in pixels
MM = 3 / DISK_R                     # mm per crop pixel: disks are 6 mm wide
FOUND = 0.5                         # lowest score of a disk
SURE = 0.99                         # below this confidence, a person should check the zone
TEMPERATURE = 1.14                  # for --corrected; fitted on the validation set
MAX_DISKS = 20
# When to doubt the whole photo, in pixels of the reduced photo:
EDGE = 5                            # a dish closer to the edge may be cut off, and disks lost
SMALLEST = 12                       # disk radius; there were no smaller ones in the data


class Model:
    def __init__(self, path, threads=2):
        import tensorflow as tf
        self.net = tf.lite.Interpreter(path, num_threads=threads)
        self.net.allocate_tensors()
        self.input, self.output = (d[0]["index"] for d in (self.net.get_input_details(), self.net.get_output_details()))

    def __call__(self, image):
        self.net.set_tensor(self.input, image[None])
        self.net.invoke()
        return self.net.get_tensor(self.output)[0]


def crop(photo, x, y, step, res):
    """A (res, res, 3) image in [0, 1] around (x, y), with step photo pixels per pixel; black outside the photo."""
    offsets = ((np.arange(2 * res) + 0.5) / 2 - res / 2) * step - 0.5       # sample finely, then average

    def along(image, centre):
        """Linear interpolation along the first axis."""
        at = centre + offsets
        low = np.floor(at).astype(int)
        out = 0
        for i, weight in ((low, low + 1 - at), (low + 1, at - low)):
            inside = (i >= 0) & (i < len(image))
            out = out + image[i.clip(0, len(image) - 1)] * (weight * inside).astype("float32")[:, None, None]
        return out

    fine = along(along(photo.astype("float32"), y).swapaxes(0, 1), x).swapaxes(0, 1)
    return fine.reshape(res, 2, res, 2, 3).mean((1, 3)) / 255


def find_disks(out):
    """The detector's output (places, 8) as dish (x, y, width, height, score, round?) and disks (n, 3): x, y, radius."""
    score = out[:, 4:5] * out[:, 5:]                    # of disk, round dish and rectangular dish
    best = score[:, 1:].max(1).argmax()
    dish = [*out[best, :4], score[best, 1:].max(), score[best, 1] >= score[best, 2]]
    inside = (np.abs(out[:, :2] - out[best, :2]) < out[best, 2:4] / 2).all(1)
    keep = np.where((score[:, 0] > FOUND) & inside)[0]
    disks = []
    for x, y, w, h in out[keep[np.argsort(-score[keep, 0], kind="stable")], :4]:
        # Disks never overlap: drop everything within 1.5 radii of a surer one.
        if len(disks) < MAX_DISKS and all(np.hypot(x - a, y - b) > 1.5 * r for a, b, r in disks):
            disks.append((x, y, (w + h) / 4))
    return dish, np.array(disks)


def read_zone(p, corrected=False):
    """Zone diameter from the probabilities of the 181 radii, and the confidence that it is right within 3 and 2 mm."""
    middle = (p.cumsum() < 0.5).sum()
    if corrected:
        p = p ** (1 / TEMPERATURE)          # the same as dividing the logits
        p = p / p.sum()
    off = 2 * MM * np.abs(np.arange(len(p)) - middle)
    return 2 * MM * (middle + 1), p[off <= 3 + 1e-6].sum(), p[off <= 2 + 1e-6].sum()


def read_plate(photo, detector, zones, corrected=False):
    """photo: a PIL image, with the whole dish in view. corrected: see the top of this file."""
    assert photo.mode[0] not in "IF", "photos must have 8 bits per colour"
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    scale = max(photo.size) / SIZE
    if scale != 1:          # Pillow averages when it shrinks; a resize that only picks pixels gives other results
        photo = photo.resize([round(s / scale) for s in photo.size], Image.Resampling.LANCZOS)
    photo = np.asarray(photo)
    height, width = photo.shape[:2]
    step = SIZE / DETECTOR_RES
    out = detector(crop(photo, width / 2, height / 2, step, DETECTOR_RES))
    out[:, :4] *= step
    out[:, :2] += (width - SIZE) / 2, (height - SIZE) / 2
    (x, y, w, h, score, is_round), disks = find_disks(out)
    radius = np.median(disks[:, 2]) if len(disks) else 0        # all disks are 6 mm: steadier than each disk's own size
    gap = min(x - w / 2, y - h / 2, width - x - w / 2, height - y - h / 2)
    result = dict(check_photo=bool(gap < EDGE or radius < SMALLEST), disks=[],
                  dish=dict(x=x * scale, y=y * scale, width=w * scale, height=h * scale, score=score,
                            shape="round" if is_round else "rectangular"))
    for x, y, _ in disks:
        diameter, sure3, sure2 = read_zone(zones(crop(photo, x, y, radius / DISK_R, ZONE_RES)), corrected)
        result["disks"].append(dict(x=x * scale, y=y * scale, zone_mm=diameter, confidence_3mm=sure3, confidence_2mm=sure2,
                                    check_3mm=not sure3 >= SURE, check_2mm=not sure2 >= SURE))      # also if not a number
    return result


def load(folder):
    return [Model(os.path.join(folder, f)) for f in ("disk_detector.tflite", "zone_model.tflite")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models")
    p.add_argument("photo")
    p.add_argument("--corrected", action="store_true")
    a = p.parse_args()
    result = read_plate(Image.open(a.photo), *load(a.models), a.corrected)
    print(json.dumps(result, indent=1, default=lambda v: round(float(v), 4)))
