# Antibiogo
This repo includes codes written for Antibiogo's deep learning based implementation.

Original baseline paper: [Pascucci et al., *AI-based mobile application to fight antibiotic resistance*, Nature Communications 12, 1173 (2021)](https://doi.org/10.1038/s41467-021-21187-3)

This software is part of the Antibiogo application, a project of Fondation Medecins Sans Frontières.

Antibiogo is a mobile application that reads and interprets disk diffusion based Antibiotic Susceptibility Tests (ASTs) by taking a picture of the bacterial culture with a smartphone.

Antibiogo is a free, off-line-working smartphone application conceived to help the non-expert lab staff in low resource settings with the interpretation of ASTs in their daily lab activity. It will perform the analysis of AST pictures and provide advice for appropriate patient treatment.

Examples of the task
image:
![8](https://github.com/user-attachments/assets/7e0b8e81-c23b-4234-bc8d-f0147de9210c)
expected result:
![8](https://github.com/user-attachments/assets/7b09816b-0498-4a14-904e-b9a9b3728535)

## Small models for phones (`detect/`, `radius/`, `phone/`)
One model finds the dish and its disks, another measures the zone around each disk. Together they are 15 MB of TFLite files.

| Folder | What it does |
|---|---|
| `detect/` | trains and exports the detector (YOLOX-Nano, 640 px) |
| `radius/` | trains and exports the zone model (MobileNetV4-Small, 256 px), the larger models that teach it, and the small CNN |
| `phone/` | `read_plate.py` reads a photo with the two TFLite files: the reference for the app |

- **Setup:** two Python 3.12 environments, `requirements-torch.txt` (training, tests) and `requirements-tf.txt` (export, `phone/`).
  The data is read from `~/antidata.zip` (or `$ANTIDATA`), weights and YOLOX from `~/antibiogo_models` (`$YOLOX_DIR`).
- **Before the first job:** create `antibiogo_runs/logs` on scratch, where the logs go. Jobs run offline, so also download each
  pretrained model named in `runs/` once: `HF_HOME=.../hf_timm python -c "import timm; timm.create_model('NAME', pretrained=True)"`.
- **Tests:** `python -m pytest test_radius.py` in `radius/`, `test_detect.py` in `detect/`, `test_phone.py` in `phone/`.
- **Train:** `sbatch train.sbatch runs/holes.txt` in `detect/`; in `radius/`, `phase2.sbatch` and `phase3.sbatch` (teachers and phone
  models), `runs/mn4_views.sh` (the teachers' outputs), then `sbatch phase3.sbatch runs/mn4_distilled.txt`.
- **Export:** see the top of `detect/export.py` and `radius/export.py`.

Do not tune on the test set: it was used once, for the final numbers.

The earlier models (`xyr/`, `yolo/`) are in the git history, at commit `3efcae5`.
