<p align="center">
  <img src="custom_components/headcount/brand/icon@2x.png" alt="HeadCount icon" width="128" height="128">
</p>

<h1 align="center">HeadCount</h1>

<p align="center">
  <strong>Local people counting for any Home Assistant camera.</strong><br>
  No cloud, no GPU, no add-on.
</p>

<p align="center">
  <a href="https://hacs.xyz/docs/faq/custom_repositories/"><img src="https://img.shields.io/badge/HACS-Custom-41BDF5.svg" alt="HACS Custom"></a>
  <a href="https://github.com/loydlobo7/ha-headcount/releases"><img src="https://img.shields.io/github/v/release/loydlobo7/ha-headcount" alt="GitHub release"></a>
  <a href="https://github.com/loydlobo7/ha-headcount/actions/workflows/validate.yml"><img src="https://github.com/loydlobo7/ha-headcount/actions/workflows/validate.yml/badge.svg" alt="Validate"></a>
  <a href="https://github.com/loydlobo7/ha-headcount/actions/workflows/tests.yml"><img src="https://github.com/loydlobo7/ha-headcount/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/loydlobo7/ha-headcount" alt="License: MIT"></a>
</p>

---

HeadCount adds a **People count** sensor to every camera in Home Assistant, right on the camera's own device page, whatever the brand. Detection runs on your Home Assistant machine with a pretrained YOLOX-Nano model executed in pure numpy, so there is nothing extra to install and no image ever leaves your home.

<!-- Add a screenshot of the sensor on a camera's device page, saved as docs/screenshot.png, then uncomment:
![HeadCount sensor on a camera's device page](docs/screenshot.png)
-->

```
Device: Living room cam (any brand)        Area: Living room
├─ camera.living_room_cam                  ← your camera integration
└─ sensor.living_room_cam_people_count = 2 ← HeadCount
```

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Setup](#setup)
- [Options](#options)
- [The sensor](#the-sensor)
- [Examples](#examples)
- [How it works](#how-it-works)
- [Accuracy and limits](#accuracy-and-limits)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Updating and removing](#updating-and-removing)
- [Privacy](#privacy)
- [Model and credits](#model-and-credits)
- [Contributing and development](#contributing-and-development)
- [Support](#support)
- [License](#license)

## Features

- **Works with any camera** Home Assistant can take a snapshot from, whatever the brand or camera integration.
- **Zero configuration.** One setup covers every camera. New, removed, moved or re-enabled cameras are picked up automatically.
- **Lives on the camera's device**, so the sensor appears on the camera's page and in its area, ready for area-based automations.
- **Fully local.** No cloud account, no API key, no internet connection needed.
- **No extra hardware or add-ons.** No Coral, no GPU, no NVR; it runs on the CPU Home Assistant already has.
- **Tunable** from the UI: detection detail, confidence, and cameras to skip.
- **Long-term statistics** for every count, so you can graph how busy a space is over days and weeks.

## Requirements

| | |
| --- | --- |
| Home Assistant | 2026.2 or newer (tested on 2026.2.3 and 2026.10.4) |
| Installation type | Home Assistant OS or Container. Core and Supervised installs are deprecated by Home Assistant and not tested. |
| Hardware | Any machine Home Assistant runs on. Faster CPUs count more often; see [Performance](#performance). |
| Python packages | `numpy` and `Pillow`, both already included in Home Assistant OS and Container |
| Cameras | Any Home Assistant `camera` entity that returns a still image |
| Icon | Shown in Home Assistant 2026.3 and newer, which load icons from the integration itself |

## Installation

### HACS (recommended)

[![Open your Home Assistant instance and open this repository in HACS.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=loydlobo7&repository=ha-headcount&category=integration)

Or step by step:

1. Open **HACS** in Home Assistant.
2. Three dots menu (top right) > **Custom repositories**.
3. Repository: `https://github.com/loydlobo7/ha-headcount`, type: **Integration** > **Add**.
4. Search for **HeadCount** in HACS, open it and click **Download**.
5. Restart Home Assistant.

### Manual

1. Download the latest release from the [releases page](https://github.com/loydlobo7/ha-headcount/releases).
2. Copy the `custom_components/headcount/` folder into your Home Assistant `config/custom_components/` folder, so you have `config/custom_components/headcount/manifest.json`.
3. Restart Home Assistant.

## Setup

[![Open your Home Assistant instance and start setting up HeadCount.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=headcount)

1. Settings > Devices & services > **Add integration**.
2. Search for **HeadCount** and click **Submit**.

That is all. Every camera gets a **People count** sensor within about 10 seconds. HeadCount can only be set up once; that one setup covers all cameras.

## Options

Settings > Devices & services > HeadCount > **Configure**. Changes apply immediately.

| Option | Default | Meaning |
| --- | --- | --- |
| Detection detail | Accurate | **Fast** (416 px, one pass), **Balanced** (640 px plus a 416 px pass), **Accurate** (800 px plus a 416 px pass). Higher finds smaller, more distant people and is needed for groups above about 10, but takes longer. Lower it if `detection_time_ms` gets close to 10 seconds. |
| Detection confidence | 0.40 | How sure the model must be before it counts a person (0.20 to 0.90). Lower finds more people, including partly hidden ones, but risks counting things that are not people. Higher avoids false counts but misses more people. |
| Cameras to skip | none | These cameras get no sensor; existing sensors for them are removed. |

Which detail level to choose:

| Scene | Suggested detail |
| --- | --- |
| Doorbell, hallway, small room (1 to 5 people) | Fast |
| Living room, office, shop (up to about 10 people) | Balanced |
| Large rooms, events, crowds | Accurate |

## The sensor

One sensor per camera device, named **People count**, on the camera's own device page.

| | |
| --- | --- |
| State | Number of people in the latest snapshot |
| State class | `measurement`, so long-term statistics are kept |
| Update interval | Every 10 seconds per camera |
| Unavailable when | The camera cannot provide a snapshot, or the image cannot be processed; it recovers automatically |

| Attribute | Meaning | Stored in history |
| --- | --- | --- |
| `camera` | The camera entity that was counted | Yes |
| `detection_time_ms` | How long the last detection took, in milliseconds | No |
| `detections` | Score and box (x1, y1, x2, y2 in image pixels) for each person found | No |

When a device has several camera entities (for example a main and a sub stream), only one sensor is created, on the full resolution stream. Cameras without a device, such as some YAML cameras, get a sensor named after the camera.

## Examples

Your sensor's entity ID depends on the camera's name (and, on newer Home Assistant versions, its area). Find it on the camera's device page and use it in place of the ones below.

### Turn lights on when someone is in the room

```yaml
automation:
  - alias: "Living room lights on when someone is there"
    triggers:
      - trigger: numeric_state
        entity_id: sensor.living_room_cam_people_count
        above: 0
    actions:
      - action: light.turn_on
        target:
          area_id: living_room
```

### Turn everything off when the room has been empty for 15 minutes

```yaml
automation:
  - alias: "Living room off when empty"
    triggers:
      - trigger: numeric_state
        entity_id: sensor.living_room_cam_people_count
        below: 1
        for:
          minutes: 15
    actions:
      - action: light.turn_off
        target:
          area_id: living_room
```

### Get a notification when a space gets busy

```yaml
automation:
  - alias: "Garden is busy"
    triggers:
      - trigger: numeric_state
        entity_id: sensor.garden_cam_people_count
        above: 8
        for:
          minutes: 2
    actions:
      - action: notify.notify
        data:
          message: "{{ states('sensor.garden_cam_people_count') }} people in the garden"
```

### Total people across all cameras

Add a template sensor (Settings > Devices & services > Helpers > Create helper > Template > Template a sensor) with this state template:

```jinja
{{ integration_entities('headcount') | map('states') | map('int', 0) | sum }}
```

Note that someone seen by two cameras at once is counted twice.

### Dashboard card

```yaml
type: history-graph
title: People today
hours_to_show: 24
entities:
  - entity: sensor.living_room_cam_people_count
  - entity: sensor.garden_cam_people_count
```

## How it works

1. **Finding cameras.** Cameras are read from the entity registry. A device with several camera entities gets one sensor on the full resolution stream; entities with `fluent`, `sub` or `low` in the ID are only used as a fallback, because distant people need the pixels. Camera changes trigger a reload after 10 seconds, so a burst of changes reloads once.
2. **Taking snapshots.** Every 10 seconds each camera's snapshot is requested (1280 px wide where the camera supports scaling). Only one image is processed at a time, so with many cameras on a slow machine each camera is simply counted less often instead of overloading it.
3. **Preparing the image.** The image keeps its aspect ratio and is scaled so its longer side matches the detection detail size, padded to a multiple of 32. JPEG images are downscaled while decoding, which keeps 4K snapshots cheap.
4. **Detecting people.** YOLOX-Nano finds people in the image. Above the model's trained size (416 px), a second pass at 416 px supplies large, close people (taller than 40% of the image), because the model splits someone filling the frame into two boxes when run larger than it was trained for.
5. **Removing duplicates.** Boxes from both passes are merged by non-maximum suppression at an overlap of 0.6, which still keeps people standing close together apart. The remaining boxes are the count.

Home Assistant's container image (Alpine, musl) has no wheels for onnxruntime or OpenCV, so the model runs in a small numpy runtime (`detector.py`) that implements the 10 operators YOLOX-Nano uses. That is why HeadCount needs no add-on and no extra packages.

## Accuracy and limits

- YOLOX-Nano is a small model chosen to run on a CPU. It counts clearly visible people well; it can miss people who are mostly hidden, very small in the frame, or in dark or low quality infrared night images.
- Measured on test photos (confidence 0.4). Small groups (1, 2, 3, 5 and 7 people, and an empty scene) are counted correctly at every detail level. Crowds:

  | Photo | Fast | Balanced | Accurate |
  | --- | --- | --- | --- |
  | Indoor group of about 70 | 10 | 26 | 35 |
  | Outdoor crowd of about 100 | 11 | 28 | 33 |
  | Dark indoor crowd | 4 | 16 | 17 |

  Remaining misses in crowds are mostly people largely hidden behind others.
- The count is per snapshot, not tracked over time: someone walking past may be counted in one snapshot and not the next. Use `for:` in automations to smooth this out.
- HeadCount counts people; it does not recognise who they are.

## Performance

Measured on a desktop PC, end to end per image:

| Detail | Time per image |
| --- | --- |
| Fast | about 180 ms |
| Balanced | about 520 ms |
| Accurate | about 700 ms |

A Raspberry Pi class machine is expected to be 5 to 8 times slower (Accurate roughly 4 to 6 seconds). Check the `detection_time_ms` attribute on your own hardware. Results from other devices are very welcome: please share yours in the [issues](https://github.com/loydlobo7/ha-headcount/issues).

Each camera is counted at most every 10 seconds, and images are processed one at a time. With many cameras on slow hardware, each camera is counted roughly every 10 seconds plus the time spent waiting for the other cameras' detections.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| A camera has no People count sensor | Check the camera entity is enabled and not in **Cameras to skip**. New cameras get a sensor about 10 seconds after they appear. |
| The sensor is unavailable | The camera did not return a snapshot. Open the camera entity: if it shows no image, fix the camera first. The sensor recovers on its own. |
| Too few people counted | Raise **Detection detail**, or lower **Detection confidence** a little (for example 0.30). Check the camera's main stream is used (the `camera` attribute). |
| Things that are not people are counted | Raise **Detection confidence** (for example 0.50 or 0.60). |
| `detection_time_ms` is close to 10 seconds, or the CPU is busy | Lower **Detection detail**, or skip cameras you do not need. |
| Poor counts at night | Infrared images are harder for the model. Better lighting or a camera with good night mode helps. |

### Debug logging

Add this to `configuration.yaml`, restart, and check Settings > System > Logs:

```yaml
logger:
  logs:
    custom_components.headcount: debug
```

### Diagnostics

Settings > Devices & services > HeadCount > three dots > **Download diagnostics**. The file contains your options, the model fingerprint, and each sensor's state and detection time. It contains no images.

## FAQ

**Does it send images anywhere or store them?**
No. Snapshots are processed in memory on your Home Assistant machine and discarded.

**Does it need the internet?**
No. Once installed it works fully offline.

**Do I need Frigate, a Coral or a GPU?**
No. HeadCount runs on the CPU. If you already run Frigate, it can coexist with HeadCount.

**Can it recognise faces or specific people?**
No. It only counts people.

**Can I change how often it counts?**
Not at the moment: each camera is counted every 10 seconds at most. Lower **Detection detail** to make each count faster.

**How many cameras can it handle?**
There is no fixed limit. Images are processed one at a time, so more cameras on slower hardware means each camera is counted less often (see [Performance](#performance)).

**Does it count pets?**
No. The model's person class is used, and other objects are ignored.

## Updating and removing

**Updating:** HACS shows an update when a new release is out. Click **Update**, then restart Home Assistant.

**Removing:**

1. Settings > Devices & services > HeadCount > three dots > **Delete**. All People count sensors are removed.
2. In HACS, open HeadCount > three dots > **Remove**.
3. Restart Home Assistant.

## Privacy

Images are processed in memory on your Home Assistant machine and never stored or sent anywhere. Still, only count people where they would expect a camera: never point cameras into private spaces such as bathrooms or bedrooms, and follow the camera and privacy laws where you live. For occupancy inside private rooms, use radar presence sensors instead.

## Model and credits

- YOLOX-Nano from [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), release 0.1.1rc0, `yolox_nano.onnx` (sha256 `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`), Apache-2.0 licence, see [`model/LICENSE-YOLOX`](custom_components/headcount/model/LICENSE-YOLOX).
- Converted to `model/yolox_nano.npz` (3.4 MB) by `tools/convert_model.py`. The bundle records the source model's sha256, shown in the integration's diagnostics.
- At 416, 640 and 800 px the numpy runtime matches onnxruntime to within 3.2e-4 on test images and finds the same people.

## Contributing and development

Bug reports, hardware performance results and pull requests are welcome. Please open an [issue](https://github.com/loydlobo7/ha-headcount/issues) before starting on a larger change.

### Running the tests

Home Assistant's test harness needs Linux or WSL and Python 3.14:

```bash
pip install -r requirements_test.txt
pytest
```

Code style is checked with [ruff](https://docs.astral.sh/ruff/):

```bash
ruff check .
ruff format .
```

Every push runs HACS validation, Home Assistant's hassfest, ruff and the tests on GitHub Actions.

### Model tools

The tools need a development machine with `onnx` and `onnxruntime` (not needed in Home Assistant):

```bash
pip install -r requirements_dev.txt

# Rebuild the model bundle
python tools/convert_model.py yolox_nano.onnx custom_components/headcount/model/yolox_nano.npz

# Compare counts across settings, check numpy against onnxruntime, draw boxes
python tools/evaluate.py yolox_nano.onnx snapshot1.jpg snapshot2.jpg \
    --sizes 416 640 800 --ious 0.6 --scores 0.3 0.4 --draw out/ --draw-size 800
```

The icon is drawn by `python tools/make_icon.py`, which writes `brand/icon.png` and `brand/icon@2x.png`.

To tune for a real scene, save a camera snapshot where the true number of people is known and run `evaluate.py` on it. The `sensor` line shows exactly what the sensor would report at each size.

### Project layout

```
custom_components/headcount/
├─ __init__.py       setup, and reloading when cameras change
├─ config_flow.py    setup and options screens
├─ coordinator.py    snapshot and count, per camera
├─ sensor.py         one sensor per camera device
├─ detector.py       YOLOX-Nano in numpy (no Home Assistant imports)
├─ diagnostics.py    downloadable diagnostics
├─ brand/            icon shown in Home Assistant and HACS
└─ model/            model weights and their licence
tests/               pytest suite (Home Assistant test harness)
tools/               model conversion, evaluation and icon scripts
```

## Support

- Questions and bugs: [GitHub issues](https://github.com/loydlobo7/ha-headcount/issues). The bug report form asks for the details needed to help, including diagnostics.
- If HeadCount is useful to you, a star on GitHub helps others find it.

## License

[MIT](LICENSE) © 2026 Loyd Lobo. The bundled YOLOX-Nano model is Apache-2.0, see [Model and credits](#model-and-credits).

This project is not affiliated with or endorsed by Home Assistant or Nabu Casa.
