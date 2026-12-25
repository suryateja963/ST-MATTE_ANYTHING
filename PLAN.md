# ST-MATTE_ANYTHING: implementation plan

A MatAnyone2 video matting node for Nuke 17.1 Non-commercial. Connect a plate and rough masks, press Solve, get a soft alpha for each person across the shot.

This is the single plan. It was written on 20 December 2026.

## Decisions

| Topic | Choice |
|---|---|
| Use | Learning and personal, non-commercial only |
| Nuke | 17.1v3 Non-commercial, Windows |
| Language | Python. Third-party compiled plugins don't load in Non-commercial |
| People | No fixed limit. One `masks` input, one layer per person |
| Correction masks | Any frame, blended with an adjustable length (default 8 frames) |
| Sizes | Nuke output is at most HD, or full plate size with the option of step 21; the command line tool outputs full plate size |
| Colour | The model is fed viewable sRGB frames; log and linear plates are converted first |
| Process size | Default 900 on an 8 GB GPU. 1080 is far slower |
| Batch | Queue inside Nuke and a command line tool, sharing one job format |
| Cache | `C:/matanyone2_cache` |

## Where things stand

| Part | State |
|---|---|
| Worker (Step 3): several people, correction masks, EXR, colour conversion | Passes its tests on an RTX 5060 Laptop (8 GB) |
| Nuke node (Steps 4 and 5): mattes in channels, and solving with its buttons | Passes its tests in Nuke Non-commercial |
| Installer, pinned versions, portable paths | Done |
| Live-action test: 96 HD frames at 900 | 27.6 s, 2.7 GB of GPU memory, one rough mask |
| Real shots through the node (Step 8) | Two shots of 4096x2312 LogC3 EXR: one person, 52 frames, 28 s of model time; three people with two mask frames, 83 frames, 115 s |
| Nuke node built by Python | Fails in Non-commercial, so the node is a `.gizmo` |
| Smoke test (Step 1) | Passes on GPU and CPU |
| Node design spike (Step 2) | Passes in terminal mode and the normal window. A click by hand is still to do |
| Queue (Step 6): one solve at a time | Passes its tests |
| Command line tool (Step 7) | Passes its tests |
| Install and real shot test (Step 8) | Done, apart from the hand-click checks |
| Offline wheelhouse (Step 9) | Done: tested on a fresh copy, offline and online |
| ONNX backend (Step 10) | Done, optional. Matches PyTorch, but not faster and uses more GPU memory |

## Limits that shape the design

- Python gets about 10 node lookups per script run in Non-commercial, then Nuke returns `None`. So the node ships as a `.gizmo` text file and each button stays under 10 lookups. Tested in terminal mode only.
- Non-commercial refuses to render above 1920x1080, so final output from Nuke is at most HD. The command line tool has no such limit.
- Solving two people takes about twice as long as one. Correction masks add more time.
- The model expects viewable sRGB images. Log footage (such as ARRI LogC3) and linear EXR need converting first.
- The pinned OpenCV cannot read or write EXR, so EXR needs the `OpenEXR` package.
- MatAnyone2 is under S-Lab License 1.0: non-commercial use only.

## Design

```
Nuke node --Solve--> job folder (job.json) --> queue --> worker (GPU)
    ^                                                       |
    +------------- multichannel matte sequence <------------+

Command line tool --> same job folders and queue, no Nuke needed
```

### Masks
- One layer per person, named `person_<name>`, with the mask in its alpha channel (`person_<name>.a` in a Roto, shown by Nuke as `person_<name>.alpha`). `<name>` is letters and digits only.
- With no `person_` layers, the plain alpha is one person called `person`.
- With `person_` layers present, the plain alpha is ignored.
- A person with no mask pixels on any of their mask frames stops the solve with a message.
- Masks are data: written and read raw, with no colour conversion.

### Mattes
One EXR per frame, 16-bit half float, written with `OpenEXR` (pinned in `requirements.txt`). Channels: `matte.<name>` for each person, and `A` as the combined alpha (all people added together, at most 1; it was the maximum before step 19). One Read node loads it raw.

### Sizes
| Stage | Size |
|---|---|
| Solve | Short side as chosen (default 900), never above the plate |
| Mattes solved from Nuke | The plate, or scaled to fit 1920x1080 if larger |
| Node output | The plate at its own size, with the mattes scaled up to match |
| Output from the command line | Full plate size |

The worker does the upscale back to output size.

### Colour
- In Nuke, the plate is written through an sRGB Write. A "plate colour" menu covers plates still LogC3 encoded in Nuke: as read by Nuke (default), or ARRI LogC3, which is written raw and converted by the worker. Linear plates need no option, because Nuke's Write converts them.
- The command line tool takes `--colorspace srgb|linear|logc3`, and the camera formats of step 20.
- LogC3 is converted by the same worker code for both.

### Correction masks
For each person, with masks on frames `a` and `b`:
- Solve forward from `a` and backward from `b` across the frames between them.
- Crossfade linearly, centred on the midpoint, over `blend` frames or `b - a`, whichever is smaller.
- Before the first mask, use its backward solve. After the last, use its forward solve.

### Queue
- Only `ma2_queue.py` starts workers. Nuke and the command line tool only add jobs.
- A lock file holding the process ID allows one queue process at a time.
- Each job folder holds its status (waiting, running, done, failed, cancelled) and log. A job left "running" by a dead process is marked failed.
- The worker keeps its `INFO`, `PROGRESS`, `DONE` and `ERROR` output lines.
- Output is written under a temporary name and renamed when complete.
- Resuming a half-finished job is left out of version 1.

### Command line folders
```
shots/<shot>/frames/<shot>.1001.exr        (or .png, .jpg)
shots/<shot>/masks/person_<name>.1001.png
```
The mask's file name gives the person and the frame. Mattes go to `shots/<shot>/matte/`.

### Fallback if the normal window behaves differently
The node only renders the plate and masks and reads the mattes, with no button code. Solving runs from the command line tool.

### Job file
```json
{
  "frames": "src/src.%04d.png",
  "first": 1001,
  "last": 1100,
  "max_size": 900,
  "blend": 8,
  "people": [
    {"name": "personA", "masks": {"1001": "mask/personA.1001.png", "1060": "mask/personA.1060.png"}},
    {"name": "personB", "masks": {"1010": "mask/personB.1010.png"}}
  ],
  "out": "matte/matte.%04d.exr"
}
```

## Files

| File | Job | State |
|---|---|---|
| `nuke/MatAnyone2.gizmo` | The node | Done |
| `nuke/matanyone2_nuke.py` | Button actions | Done |
| `nuke/menu.py` | Menu entry | Done |
| `worker/ma2_worker.py` | Runs the model | Done |
| `worker/ma2_queue.py` | Runs jobs one at a time | Done |
| `worker/ma2_batch.py` | Command line tool | Done |
| `tests/` | Smoke and feature tests | Done |

## Behaviour that must survive the rewrite

- A mask on any frame, solved both forward and backward.
- The warmup, erode and dilate settings.
- 16-bit precision or half float alpha, with the plate's frame numbers.
- Nuke's Python environment variables kept out of the worker.
- Progress reporting and cancel.
- The old command line options.

## Test thresholds

Starting values, on the sample clip. Change them only with a written reason.

| Check | Pass |
|---|---|
| Output | Every frame written, at the expected size |
| Against the saved reference | Mean absolute difference per frame at most 0.005 |
| Stability | Mean change between frames at most 0.02 |
| Correction mask seam | At most twice the median frame-to-frame change |
| Person channels | On its mask frame, each matte overlaps its mask by at least 90% (IoU) |

Reference results come from the public sample clip only. Private footage never goes into the repository. A short CPU run at 480 covers machines with no GPU.

## Steps

Each step ends with checks that must pass before the next starts.

### 1. Test harness
Turn the manual tests into `tests/smoke_test.py`, using the sample clip in `MatAnyone2/inputs`.

- [x] One command runs the worker and applies the output, reference and stability thresholds: `tests/smoke_test.py`.
- [x] The same command has a CPU option: `--cpu`.

### 2. Prove the node design in Nuke's normal window
The riskiest part, so it comes first. Build a minimal `.gizmo` as plain text (saving from Non-commercial encrypts it) with one button, one inner Write and one inner Read.

- [x] Loads in a script with more than 20 nodes.
- [x] Counts the node lookups each button uses. Budget: 8 per button.
- [ ] A click by hand works (`tests/nuke_spike/run_spike.py --open`).

Findings: a button press has a limit of 10 lookups. Fetching the node's own inputs and the nodes inside the gizmo did not count against it, and neither did fetching a node Python still holds. Nuke writes the matte channel `A` as `rgba.alpha`.
- [x] The button works repeatedly without hitting the lookup limit.
- [x] Lists the mask layers on its input.
- [x] Reads a multichannel EXR written outside Nuke.

If any of these fails, use the fallback design or revise the plan before going on.

### 3. Worker
- [x] Reads `job.json`; old command line options still work.
- [x] Writes multichannel EXR (adds an EXR library to `requirements.txt`).
- [x] Solves several people, one at a time.
- [x] Correction masks: solves both ways from each mask and blends where they meet, with no visible jump.
- [x] Reads the next frame while the GPU works.
- [x] Stops with a clear message on an empty mask, a missing frame or low disk space.
- [x] Checks that every file was written.
- [x] Removes or marks partial output after a cancel or crash.

Tests: `tests/worker_test.py`. Two people were tested with the sample clip beside its mirror image, so people who overlap are still untested. A live-action shot read from 4096x2312 LogC3 EXR took 131 s for 96 frames, against 28 s from pre-converted HD PNG, so reading and converting large EXRs is the slow part.

### 4. The full node
Inputs `src` and `masks`; scale-down to HD for larger plates; a pass-through until a result is loaded.

- [x] An unsolved node leaves the plate unchanged.
- [x] Each person's matte appears in its own channel, and the combined alpha is correct.

Tests: `tests/node_test.py`, in terminal mode with mattes made by the test. Findings:
- Copying all channels adds the mattes without naming their layer in the gizmo.
- Python must read the mask input's channels before the first mask render, or Nuke does not know the layer yet. Step 5 must do this.
- Nuke Non-commercial will not render the node output of a plate above HD without a Reformat after it.

### 5. Buttons

| Button | Action |
|---|---|
| Add mask frame | Records the current frame as a correction mask |
| Solve | Checks the setup, writes frames, masks and `job.json`, queues the job |
| Cancel | Stops this node's job |
| Load result | Loads a finished solve, including after restarting Nuke |
| Open cache | Opens the job folder |
| Clear cache | Deletes this node's old job folders after confirmation |

- [x] Solve reports a missing Python, model or GPU, or low disk space, before rendering.
- [x] The plate is written in sRGB, set explicitly on the Write node.
- [x] Every button works in a large script.

Nuke stays busy while it renders the frames for Solve. It is free while the model runs.

Solve adds the job to the queue (Step 6). In the normal window a progress bar shows the solve and the result loads when it finishes. If Nuke is closed, the solve carries on, and Load result picks it up.

Tests: `tests/button_test.py`, with real solves in a script of more than 20 nodes; `--gui` checks the automatic load in the normal window. The buttons are pressed by script there, not clicked by hand. Findings:
- A person can have an empty mask on one mask frame (not yet on screen). The worker skips that one.
- Nuke keeps the last matte it read open, so Clear cache releases the Read before deleting, and reports anything it cannot delete.

### 6. Queue
- [x] Runs one job at a time and records waiting, running, done or failed.
- [x] With three jobs where one is broken, the other two finish.

Tests: `tests/queue_test.py`. Findings:
- The queue folder is `_queue` in the cache root, one per machine, whatever cache folder a node uses.
- A lock is held by the running process and dropped by Windows when it ends, so a stale process ID cannot block the queue.
- A worker holds a lock too, so a new queue waits for a worker that outlived the old one.
- One test run lost two waiting jobs without a message. The cause was not found and it did not happen again in four repeats. The queue now keeps a job whose files it cannot read, retries, and logs why in `queue_log.txt`.

### 7. Command line tool
- [x] Two shot folders run from one command with Nuke closed.

Tests: `tests/batch_test.py`, on PNG plates and on linear EXR plates above HD. EXR frames are read as linear unless `--colorspace` says otherwise, PNG and JPG as sRGB.

### 8. Install and test on a real shot
Add to `~/.nuke/init.py`:

```python
nuke.pluginAddPath("<your path>/ST-MATTE_ANYTHING/nuke")
```

- [x] One person, a correction mask, two or more people, a plate larger than HD.
- [x] Cancel, reopen a saved script, check colour.

Run on two private shots (nothing from them is in this repository), through the real node with Roto nodes in Nuke Non-commercial, with the plugin loaded from `~/.nuke/init.py` and not added by the test:
- One person with one mask frame, 52 frames. Three people (`person_` layers) with mask frames at the start and middle, 83 frames. Both at 4096x2312, read as ARRI LogC3.
- Nuke is busy for 40 to 50 s writing the frames. The model took 28 s and 115 s.
- Reopening a saved script keeps the node's mattes, mask frames and status. Load result works. A new solve that is cancelled leaves the earlier mattes loaded.
- Colour: the plate as Nuke wrote it matches the plate converted directly to within 0.0012 (mean). The node output keeps the plate colour (0.0013) and its alpha matches the matte file (0.0002).
- Between the two mask frames the matte changes gradually over the blend frames. Against the first mask alone, the change per frame goes up to 3.5 from 2.1 (in thousandths of the picture) for the person holding the baby, and about 1.5 times for the person at the edge. That is over the plan's limit of twice the median on two of the three people, but it is a ramp with no jump, and the person at the left moves as much without the second mask.
- **Found and fixed:** the first runs took 224 s and 637 s. PyTorch's memory cache grew until the 8 GB card was full, Windows moved it into system memory, and each frame went from 0.4 s to over 6 s. The worker now releases the cache after every frame, which keeps it under 1 GB at the same speed from the first frame to the last.

Not tested: a click by hand in the normal window (the buttons were pressed by script), people who overlap heavily, and a person who is briefly hidden. The queue tests have failed once in roughly 15 complete runs (a job left marked running by a dead process was not marked failed) and could not be made to fail again in 45 repeats under load. The cause is not known; the queue log is printed when a queue test fails.

### 9. Offline install (wheelhouse)
For a computer with no internet, or a slow one. A machine that already has a working install builds a folder of every pinned wheel, plus the MatAnyone2 source and the model file. The folder is several GB and is never committed.

- [x] `make_wheelhouse.bat` fills `wheelhouse/` from the working venv's pins: all wheels in `requirements.txt` (PyTorch CUDA 12.8 included), the pinned MatAnyone2 source as a zip, and `matanyone2.pth`.
- [x] `install_windows.bat offline [folder]` installs from that folder only (`--no-index`).
- [x] A fresh clone installed offline passes `tests/smoke_test.py`.

Findings: the wheelhouse is 36 files, 3.0 GB. One package (`antlr4-python3-runtime`) only comes as source, so the script builds it into a wheel while online. MatAnyone2 is put on the path with a `.pth` file instead of `pip install -e`, because that would need its build tool downloaded. The offline install, and the normal online install (1.9 minutes with pip's cache warm), were both run from a copy of the repository with no `venv`, `MatAnyone2` or model, and the smoke test passed on each; the offline copy also passed `tests/worker_test.py`. A decoding error showed up in the first online run (the logs were read in the Windows code page), so the worker now writes UTF-8 and everything reads it as UTF-8. Not tested: a computer with no internet at all, a different GPU, or a different Python.
Python 3.11 itself still has to be installed on the other computer. The wheels are for Windows, Python 3.11, 64-bit.

### 10. ONNX backend (optional)
Goals: curiosity about whether it is worth it. Nothing is promised.

MatAnyone2 keeps a memory of earlier frames whose size changes as the shot goes on, so it may not export as one ONNX graph. The test comes first.

- [x] Test: the network exports as six blocks (image encoder, mask encoder, deep mask encoder, memory read, first-frame read, decoder) with `torch.export` then `torch.onnx.export(dynamo=True, opset_version=18)`. The old TorchScript exporter fails on adaptive pooling. Each block must be exported in its own process. The model's "area" resizing is rewritten as average pooling, which gives the same numbers here. The memory bookkeeping (key/value store, oldest-frame removal, running average) is rewritten in numpy in `worker/ma2_onnx_core.py`.
- [x] Decision: it works and matches. Against PyTorch float32 on the sample clip the mean difference is under 0.0002 per frame (`tests/onnx_test.py`, 6 checks, sizes 480 and 720, with a second mask frame so the backward pass and the blend are covered). On a real 96-frame shot at 900 the mean difference between the two backends is 0.00005 on average and 0.00011 at worst.
- [x] `"backend": "torch" | "onnx"` in the job file (`--backend` on the command line). PyTorch stays the default. The files are made by `worker/ma2_export_onnx.py` into `worker/onnx_models/` (about 215 MB, never committed). The extra packages are in `requirements-onnx.txt`.
- [x] Report, on the RTX 5060 Laptop (8 GB):

| | PyTorch (default, fp16) | ONNX (CUDA) |
|---|---|---|
| Sample clip, 480 p, per frame | 0.04 s | 0.079 s (same as PyTorch in fp32) |
| Real shot, 96 frames at 900 | 136 s | 1160 s (with default CUDA settings), about 50 s for 12 frames with tuned settings |
| GPU memory above idle at 900 | 4.1 GB | 7.1 GB (nearly the whole card) |
| On CPU, 480 p, per frame | not measured | 2.1 s |

Findings: ONNX is not faster and uses more GPU memory, so there is no reason to choose it for speed. It matches PyTorch closely, so it is a working option. The install saving is smaller than it looks: onnxruntime is 393 MB against 4.2 GB for torch, but the worker still imports torch and onnxruntime-gpu uses torch's CUDA libraries, so torch cannot be removed. onnxruntime-gpu 1.32 is built for CUDA 13 and does not work with torch's CUDA 12.8, so `requirements-onnx.txt` pins 1.23.2. The first GPU run spends about a minute compiling kernels. DirectML (non-NVIDIA GPUs) fails inside the model, so that is not supported. Not tried: fp16 ONNX models, TensorRT.

### 11. Watermark, and three input fixes
- [x] Watermark (`worker/ma2_watermark.py`): the EXR header always names the tool; with text, the header also carries it; optional preview pictures (`matte/preview/`); optional text drawn into the matte pixels (off by default because it changes the alpha). Set from the Nuke node (three knobs), `ma2_batch.py` (`--watermark...`) or the job file. `tests/worker_test.py` has 6 checks for it.
- [x] `ma2_batch.py` now accepts `.tif` / `.tiff` plates.
- [x] The worker reads EXR plates whose colour channels are named `r/g/b`, `red/green/blue`, `rgba.red...`, or grouped such as `ViewLayer.Combined`.
- A reported failure on shot names with digits (for example `SHOT-112.1001.exr`) could not be reproduced: the frame-name pattern parses it. Not changed.
- [x] The model file is checked against a pinned SHA-256 before it is loaded (it is a Python pickle); a file passed with `--ckpt` is not checked. An empty `cache_root` already means `~/matanyone2_cache`; the shipped config keeps `C:/matanyone2_cache` by choice. Not done, on purpose: Linux/macOS installers (the queue uses Windows file locking), CI (free runners have no GPU), file permission bits (no effect on Windows).

### 12. Minimum requirements, measured
One private 4K plate (LogC3 EXR, one person), 16 frames per run, on the RTX 5060 Laptop (7.9 GB). A smaller card was imitated by capping PyTorch's GPU memory, which is an approximation: a real card also loses memory to the driver and display.

| GPU memory cap | size 900 | size 720 | size 480 |
|---|---|---|---|
| 8 GB (no cap) | ok, peak 1.85 GB | ok, 1.24 GB | ok, 0.63 GB |
| 6 GB | ok | ok | ok |
| 4 GB | ok | ok | ok |
| 3 GB | ok | ok | ok |
| 2 GB | out of memory | ok | ok |

- A full 96-frame solve of the same shot at 900 peaked at 2.7 GB, so a 4 GB card has room at 900, and a 3 GB card is marginal at 900 and fine at 720. This was measured at the card's real size only for the 96-frame run; the caps above used 16 frames.
- System RAM: the worker peaked at 2.7 GB on the 4K plate at every size (reading the full-size plate dominates), so 8 GB of RAM should be enough for one person. Not measured: 1080p plates, several people, 8K plates.
- CPU only (`--device cpu`), 6 frames including start-up: 17 s at size 480 (RAM 2.3 GB) and 31 s at 720 (RAM 3.3 GB). That is about 3 to 5 s per frame, usable for short shots. It is an earlier guess corrected: CPU is not "too slow to use".
- Not testable here: AMD or Intel GPUs, Linux, macOS, other Nuke versions, other NVIDIA cards.

### 13. Extra tests, run in order
1. **Fresh install from GitHub** (new folder, no `venv`, `MatAnyone2` or model): install 140 s, smoke test PASS, `tests/worker_test.py` 31 of 31. This also downloaded the model and passed the SHA-256 check.
2. **Long shot, 300 frames** (a 96-frame 4K plate played forward and back, one person): 533 s in total, 1.65 to 1.69 s per frame in each third of the run (no slowing down), peak GPU memory allocated 2.70 GB (same as the 96-frame run), peak system RAM 2.70 GB, flat. The card's total in use above idle rose from 3.6 to 4.2 GB, which is the memory pool, not a leak, because the allocated peak did not change.
3. **Hidden person and overlap** (made up from the public sample clip, 30 frames; "truth" is the model's own matte of the person alone, so this checks consistency, not real ground truth). Hidden: a flat grey block covers the person on frames 10 to 17. The matte goes to nothing while covered and comes back at IoU 1.00 on the first frame after. Overlap: a mirrored copy of the person pasted in front, overlapping up to 65% of the first person. Both mattes match their truth at IoU 0.99 on every frame and never swap. A real shot with a hand-drawn mask and a person who leaves and returns has not been tested.
4. **Buttons**: `button_test --gui` 2 of 2 (the Solve button, then the result loads by itself). Clicking by hand is still not done.
5. **Odd plates** (12 frames each from the sample clip, process size 480): 1999x1081 8-bit PNG, 641x359, 16-bit PNG, 16-bit TIFF, grey PNG, JPG, half-float linear EXR, first frame number 86400, mask on frame 6 instead of the first. 9 of 9 produced a matte at the plate's size with IoU 0.93 to 0.98 against the mask on the mask frame.
6. **Watermark look**: a preview picture with the text at the bottom-right, readable and clear of the picture. Seen by eye on one picture.

### 14. Phase P1: 4K speed, and a lost-job bug in the queue
- [x] On a real 4K LogC3 plate, colour conversion on one CPU thread was 34 of 46 s. It now runs on bands of rows on several threads, with two loader threads: 21.5 s, and the matte is identical to before (largest pixel difference 0). Numbers in `BENCHMARKS.md`.
- [x] Queue: two jobs added within one Windows clock tick got the same ticket file name, so one overwrote the other and that job never ran (it stayed "waiting"). Ticket names now always increase. `tests/queue_test.py` checks it with a clock that stands still; with the old code 3 jobs left 1 ticket. This is very likely the cause of the unexplained queue failures noted in step 6.

### 15. Uncertainty channels and edge refinement
- [x] `uncertainty` (job file, `--uncertainty`, node checkbox): channel `uncertainty.<name>`, the larger of softness 4a(1-a) and overlap with another person's matte. Chosen by measurement; comparing extra solves cost 3 times the time for little gain and was dropped. It cannot see confident mistakes.
- [x] `refine_edges` (job file, `--refine-edges`, node checkbox): colour guided filter on the enlarged matte near edges, using the full-size plate. Small gain on the synthetic cases at 1080p and 4K, except grain plus JPEG at 1080p (slightly worse). Off by default. A first version gave not-a-number pixels on some 4K frames (single-precision rounding), found by the benchmark and fixed.
- [x] Tried and dropped: process size 1440 (no overall gain, 7.8 GB, about 10 times slower).
- [x] Tried, not added: a second full-resolution pass on edge tiles. 1 to 7 percent better edge SAD than the guided filter alone, about 4.5 s per 4K frame per person, sheer cloth unchanged.
- [ ] Recovering hair strands, sheer cloth and glass. The second pass did not do it; what is left to try is a different or fine-tuned model. Not solved.

### 16. Mask preparation, and a full test run
- [x] `keep_outline` (job file, `--keep-outline`, node checkbox "keep mask outline"): fills only enclosed pinholes instead of dilating and eroding the whole mask. About 3% less edge error on accurate masks, slightly worse with heavy motion blur, off by default. Keeping soft mask values was tried and dropped. Numbers in `BENCHMARKS.md`.
- [x] All test programs run: smoke, worker 44 of 44, batch 5 of 5, queue 15 of 15, ONNX 6 of 6, node 24 of 24, button 19 of 19. The button test now also solves from Nuke with "refine edges", "uncertainty channels" and "keep mask outline" ticked (by script, not by hand).
- [x] `tests/worker_test.py --part 1/2` and `--part 2/2` can run side by side.

### 17. Quality guard
- [x] `tests/quality_test.py`: solves four small drawn shots (hair, motion blur, dark on dark, two people crossing; hair and crossing also with "refine edges" and "keep mask outline") at 1280x720, size 480, and compares the mattes with saved scores (`tests/quality_reference.json`). About 30 s on its own. Fails if a score is worse than the saved one by more than a set margin, usually 3 to 5%.
- [x] Checked that harmless changes pass (a repeat run, full precision instead of fp16, the ONNX backend) and that nine kinds of damage fail: no warm-up, a smaller process size, over-eroded masks, red and blue swapped, plates one frame late, a blurred matte, not-a-number pixels, edge refinement doing nothing, `keep_outline` ignored.
- Limits: the crossing shot has wider margins (up to 15%) because rounding alone moves its scores by up to 11%. Tested on one GPU only; another card may need its own reference. Drawn shots: a pass means "not worse than before", not "good on real footage".
- After a change that is meant to alter the mattes: run it, check the numbers, then `--update-reference`.

### 18. Install checker, uninstall, licence and limitations pages
- [x] `check_install.bat` (`worker/ma2_doctor.py`, standard library only): checks plugin files, Python, package versions, GPU, model checksum, memory, cache folder and Nuke set-up, and gives a fix for each problem. `--solve` also mattes two frames. Changes nothing; shows the user folder as `~`.
- [x] `tests/doctor_test.py`, 15 of 15: a healthy copy, 13 broken set-ups made in a temporary folder (each must give exactly the right message, with a fix), and a real run. A first version of the batch file called the wrong `find` when started from Git Bash; fixed.
- [x] `UNINSTALL.md`, `KNOWN_LIMITATIONS.md`, `LICENSE_INVENTORY.md`. The README's link to the MatAnyone2 licence was dead and is fixed.
- [x] `install_windows.bat` can be run again to update: it keeps a `venv` that works. Before, it stopped with "a virtual environment already exists" when Python came from uv. Checked for the venv step only, in a throwaway folder; not a full second install.

### 19. No line between people who touch
- [x] The combined alpha `A` is now the people's mattes added together, at most 1. It was the larger of the two, which left a half-transparent line where two people touch, because each edge pixel is only partly covered by each person. `matte.<name>` channels are unchanged, and so is `A` wherever only one person is present. The watermark is put on after adding, so it is not doubled.
- [x] Checked on two real shots (private). See-through pixels in the contact area, old and new: 20.5% to 0.4%, 38.8% to 4.7% and 49.5% to 44.1% on frames of one shot; 3.1% to 0.7%, 11.5% to 8.8% and 8.4% to 3.0% on the other. The frames that barely improve have a fast, blurred hand at the contact: the two mattes themselves stop short of each other. Not solved.
- [x] Tests: worker 48 of 48, quality 6 of 6 with unchanged scores, batch, smoke, queue, doctor, ONNX, node and button tests pass.

### 20. More camera colour formats (version 2)
- [x] `worker/ma2_colour.py`: ARRI LogC4, Sony S-Log3 (S-Gamut3.Cine and S-Gamut3), Panasonic V-Log and RED Log3G10, for `--colorspace`, job files, the batch tool and the node's "plate colour" menu. Defaults and existing formats are unchanged.
- [x] Checked against OpenColorIO 2.4 as shipped with Nuke (saved values in `tests/camera_colour_reference.json`): largest difference 0.0014%. For LogC4 and S-Log3 that is after allowing for a small colour shift in the config itself, which goes to ACES white and back with two different methods; the worker converts directly.
- [x] A made-up S-Log3 plate gives the same matte as its sRGB original (mean difference 0.00004). Read as sRGB by mistake it is 0.00257 on this easy clip, so the wrong setting may not be obvious.
- [ ] Real footage from these cameras. Not tested: none was at hand.
- Not added: OCIO in the worker (a new dependency; Nuke's Read already does it), Canon, Blackmagic and DaVinci formats.

### 21. Full-size mattes from Nuke (version 2)
- [x] Checkbox "full-size mattes", off by default. For plates above HD the worker reads the plate files behind the Read node itself and writes mattes at the plate's size. Nuke Non-commercial cannot render above HD, and its limit is not worked around: Nuke only writes the masks and one HD picture.
- [x] That picture is compared with the plate file (`plate_check` in the job file). It finds the colour space, and stops the job with a message if the file does not look like the plate in Nuke or has another size.
- [x] Refused with a message before solving: a node between the Read and the plate (Dots are fine), a frame offset, a missing frame, other file types. Mask erode and dilate are scaled so they mean the same as at HD.
- [x] `tests/fullsize_test.py`, 16 of 16 in Nuke Non-commercial: linear EXR, raw S-Log3, refine edges, the refusals and a plate that looks different. Also a private 4096x2312 LogC3 shot through the node, 8 frames: 18.6 s against 13.4 s at HD, both 1.85 GB.
- [x] Quality measured (`BENCHMARKS.md`): hardly any gain. More detail needs a better model, not more pixels.
- Not tested: a licensed Nuke, stereo or multi-part EXR.

### 22. Clean edge colour and spill removal (version 2)
- [x] Two controls on the node, both off by default. They are ordinary Nuke nodes inside the gizmo, so they work live on the plate at its own size and colour, and the alpha and `matte.<name>` channels never change.
- [x] "clean edge colour": estimates the person's and the background's colour near each soft pixel from blurred, alpha-weighted copies of the plate, and removes the background's share (the blur fusion method of Forte, 2021). Solid pixels are left exactly as they are.
- [x] "remove spill" (green or blue; gentle, medium, strong): cuts the screen's channel to a limit between the larger of the other two (gentle) and their average (strong).
- [x] `tests/spill_test.py`, 10 of 10 in Nuke Non-commercial, on a drawn person with known colour: edge error 23.0 to 14.6 on green and 39.1 to 24.0 on blue; the screen's tint at the edges drops to 0.
- [x] Three private 4K green-screen shots, one frame each, through the node: the green tint at the edges drops from 65-97 to under 0.1 (x1000), and yellow, red and skin look unchanged with "gentle". Thin hair beside bare skin picks up a faint reddish edge.
- Not done: the command line tool, matching the light of the new background, and raw log plates, which should be converted before these controls are used.
