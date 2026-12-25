# ST-MATTE_ANYTHING

[MatAnyone2](https://github.com/pq-yang/MatAnyone2) video matting for Nuke. The model runs in its own Python process, outside Nuke.

## Status

- **Works:** the worker (`worker/ma2_worker.py`): several people, correction masks, EXR output and LogC3 or linear input. Its job file format is described at the top of the script.
- **Works:** the Nuke node (`nuke/MatAnyone2.gizmo`) solves from inside Nuke and loads the mattes into channels.
- **Works:** a job queue (`worker/ma2_queue.py`), so solves from several nodes run one at a time, even after Nuke is closed.
- **Works:** a command line tool that solves shot folders without Nuke, at full plate size.

Steps 1 to 10 of [PLAN.md](PLAN.md) are built and tested, on an RTX 5060 Laptop (8 GB) with Nuke 17.1 Non-commercial. Not yet checked: clicking the buttons by hand, heavily overlapping people, and a person who is hidden for a while. See PLAN.md for the test results.

## Setup (Windows, NVIDIA GPU)

Needs Git, and Python 3.11 (or [uv](https://docs.astral.sh/uv/)).

```powershell
git clone https://github.com/suryateja963/ST-MATTE_ANYTHING.git
cd ST-MATTE_ANYTHING
.\install_windows.bat
```

Then check the install. It says what is wrong and how to fix it, changes nothing, and `--solve` adds a short test solve:

```powershell
.\check_install.bat --solve
```

To remove the plugin, see [UNINSTALL.md](UNINSTALL.md). Before relying on it, read [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

### Without internet

On a computer that already has a working install, build a folder of every wheel, the MatAnyone2 source and the model (about 3 GB, not part of this repository):

```powershell
.\make_wheelhouse.bat
```

Copy this repository and the `wheelhouse` folder to the other computer, install Python 3.11 there, then run:

```powershell
.\install_windows.bat offline wheelhouse
```

## Use it in Nuke

Add this to `~/.nuke/init.py`, then pick AI > MatAnyone2 from the Nodes menu:

```python
nuke.pluginAddPath("<your path>/ST-MATTE_ANYTHING/nuke")
```

1. Connect the plate to `src` and a Roto to `masks`. For several people, give each one a layer named `person_<name>`.
2. Go to a frame where the mask is good and press **add mask frame**. Add more frames to correct the matte.
3. Press **solve**. The mattes load when it finishes, or press **load result**.

For a plate above HD, tick **full-size mattes** to get mattes at the plate's own size. The plate must come straight from a Read node. Edge quality is about the same as an enlarged HD matte.

To put the person over a new background, tick **clean edge colour**: it takes the old background's colour out of hair and soft edges. For a green or blue screen, also set **remove spill**. Both work at once, without solving again, and never change the alpha.

The alpha holds everyone (the people's mattes added together, at most 1), and `matte.<name>` holds each person.

## Use it without Nuke

Each shot is a folder:

```
shots/sh010/frames/sh010.1001.exr          (or .png, .jpg, .tif)
shots/sh010/masks/person_anna.1001.png     person and frame come from the name
```

```powershell
venv\Scripts\python.exe worker\ma2_batch.py shots\sh010 shots\sh020
```

Mattes are written to `shots/sh010/matte/`. EXR frames are read as linear and other files as sRGB. For log footage, add `--colorspace` with one of:

| Value | Footage |
|---|---|
| `logc3` | ARRI LogC3 (EI 800) |
| `logc4` | ARRI LogC4 |
| `slog3` | Sony S-Log3, S-Gamut3.Cine |
| `slog3sg3` | Sony S-Log3, S-Gamut3 |
| `vlog` | Panasonic V-Log |
| `log3g10` | RED Log3G10 |

In Nuke, use the node's "plate colour" menu, and only when the plate looks flat because it is still log encoded.

## Test

Run the worker on the sample clip:

```powershell
venv\Scripts\python.exe worker\ma2_worker.py --frames "MatAnyone2/inputs/video/test-sample1/%05d.jpg" --mask MatAnyone2/inputs/mask/test-sample1.png --first 0 --last 29 --ref 0 --out "out/alpha.%04d.png"
```

The model file (141 MB) downloads on the first run.

Run the tests:

```powershell
venv\Scripts\python.exe tests\smoke_test.py
venv\Scripts\python.exe tests\worker_test.py
venv\Scripts\python.exe tests\queue_test.py
venv\Scripts\python.exe tests\batch_test.py
venv\Scripts\python.exe tests\node_test.py
venv\Scripts\python.exe tests\button_test.py
venv\Scripts\python.exe tests\quality_test.py
venv\Scripts\python.exe tests\doctor_test.py
venv\Scripts\python.exe tests\onnx_test.py   # only after the ONNX setup below
```

## Watermark

Every EXR carries the tool's name in its header. With watermark text set (Nuke node knob, or `--watermark TEXT` on the command line) the text goes in the header too, which leaves the pixels alone. `--watermark-preview` also writes grey pictures of the matte with the text in the corner to `matte/preview/`. `--watermark-on-matte` (the node's "draw into matte pixels") draws the text into the alpha itself, which changes the data, so it is off by default.

## ONNX backend (optional)

PyTorch is the default and is the faster choice. The ONNX backend gives the same mattes (mean difference about 0.0001) but ran slower and used more GPU memory in the tests, so use it only to experiment. NVIDIA GPU only.

```powershell
venv\Scripts\pip.exe install -r requirements-onnx.txt
venv\Scripts\python.exe worker\ma2_export_onnx.py
venv\Scripts\python.exe worker\ma2_worker.py --job job.json --backend onnx
```

The export writes about 215 MB into `worker/onnx_models/` (not committed). The first GPU run takes about a minute to compile kernels. See Step 10 in PLAN.md for the numbers.

## License

The code in this repository is under [PolyForm Noncommercial 1.0.0](LICENSE.md).

MatAnyone2 and its weights are not included. They are under [S-Lab License 1.0](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt), which allows non-commercial use only. Everything else the plugin uses is listed in [LICENSE_INVENTORY.md](LICENSE_INVENTORY.md).

## Optional finishing

- `--refine-edges` (node: "refine edges"): sharpens the matte along edges using the full-size plate. A small gain in tests; can be slightly worse on very noisy plates.
- `--keep-outline` (node: "keep mask outline"): fills only pinholes in your mask and leaves its outline as drawn. About 3% less edge error in tests on accurate masks; slightly worse with heavy motion blur. Off by default.
- Masks drawn too wide: set erode higher than dilate (for example `--erode 20 --dilate 10`) to shrink them. In tests this lowered edge error by about 6% on loose masks. Do not do it on accurate masks or thin subjects.
- `--uncertainty` (node: "uncertainty channels"): adds `uncertainty.<name>`, showing partly transparent pixels and pixels two people both claim. A dark area does not prove the matte is right.
