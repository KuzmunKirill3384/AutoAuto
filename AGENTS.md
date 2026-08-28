# AGENTS.md

## Cursor Cloud specific instructions

This repo is a Raspberry Pi self-driving robot project (three standalone Python
scripts + a committed MobileNetV3-Small checkpoint `robot_action_cnn.pth`). There
is **no server, API, database, or port** — it is a hardware-bound CLI/ML pipeline.
See `README.md` (Russian) for the full hardware story and per-script commands.

### What can and cannot run in the cloud VM (no Raspberry Pi hardware)

- `main.py` and `run_robot_model.py` import `RPi.GPIO` (and `picamera2`) at module
  top level and configure GPIO on import, so they **cannot even be imported** on a
  non-Pi machine. Do not try to run them here; they require physical GPIO, a
  camera, motors (and a gamepad for `main.py`). Use `python -m py_compile` to
  syntax-check them instead.
- `train_robot_model.py` and pure-PyTorch **model inference** are the only parts
  that run in the cloud VM (CPU-only PyTorch).

### Running the trainer (`train_robot_model.py`)

- The dataset directory is **hardcoded**: `DATASET_DIR = /Users/kuzminkirill/Downloads/pi`.
  It does not read CLI args despite the README showing `--data`. To exercise it,
  create that path and drop labeled JPEGs there. Filenames must contain an action
  label substring — `forward`, `rotate_left`, or `rotate_right` (e.g.
  `forward_0001.jpg`); files matching `stop`/`backward` are ignored.
- It **writes outputs to the current working directory** (`robot_action_cnn.pth`
  and `robot_action_cnn_script.pt`). Run it from a scratch dir (e.g. `/tmp/trainrun`)
  so it does **not overwrite the committed `robot_action_cnn.pth`** in the repo root.
- First run downloads ImageNet weights from the PyTorch hub (needs internet; the
  script disables SSL verification on purpose).

### Inference with the committed model

- `run_robot_model.py` builds `mobilenet_v3_small(weights=None)`, replaces
  `classifier[3]` with a 3-class `Linear`, loads `robot_action_cnn.pth`, and
  preprocesses with a `BottomMask` (blacks out bottom 40%) + resize to 96x128 +
  normalize `(.5,.5,.5)`. That model-loading + inference core runs fine on CPU;
  only the camera/GPIO wrapper needs hardware.

### Lint / test

- No lint config and no test suite exist. Baseline check is
  `python -m py_compile main.py train_robot_model.py run_robot_model.py`.

### Dependencies

- Installed via the CPU PyTorch wheels (`torch`, `torchvision`, `pillow`, `tqdm`,
  `numpy`) — see `requirements.txt`. Pi-only packages (`RPi.GPIO`, `picamera2`,
  `pygame`, `opencv-python`) are intentionally NOT installed (they don't build on
  a non-Pi machine).
