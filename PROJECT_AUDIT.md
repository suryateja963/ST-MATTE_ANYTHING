# Project audit (Phase 1)

Read-only audit of the repository at commit `ab59592`. No code was changed for this document. "Confirmed" means read in the code or measured on this machine; "hypothesis" means not yet measured.

## 1. Architecture and data flow

```
 NUKE (nuke/MatAnyone2.gizmo, nuke/matanyone2_nuke.py)
  plate --> FitHD (reformat to <= 1920x1080) --> Write 16-bit PNG, sRGB, "raw" if LogC3
  masks (Roto, layers person_<name>) --> PNG per mask frame
  writes job.json + src/ + mask/  into  <cache>/<node>_<time>/          (matanyone2_nuke.solve)
        |
        v
 QUEUE (worker/ma2_queue.py)      one job at a time, file locks (msvcrt), tickets, status.json,
        |                         dead-process recovery, cancel file
        v
 WORKER process (worker/ma2_worker.py, own venv, PyTorch cu128)
   load_job -> preflight -> solve():
     Prefetcher thread: read_frame (PNG/EXR/JPG/TIF) -> to_srgb -> resize to internal size (INTER_AREA)
     per person, per pass (plan_passes: forward / backward from each mask frame):
        erode/dilate mask -> MatAnyone2 (PyTorch fp16, or ONNX backend) -> alpha at internal size
        -> write 16-bit PNG in .matte_work/
     blend passes (linear crossfade) -> resize alpha to output size (INTER_LINEAR)
     -> EXR  (matte.<name> per person + A = max)   [+ optional watermark, preview]
        |
        v
 NUKE reads matte EXR (Read node, raw) --> channels matte.<name>, alpha

 STANDALONE: worker/ma2_batch.py  (shot folders, full plate size) --> same queue --> same worker
 OPTIONAL:   worker/ma2_onnx_*.py, ma2_export_onnx.py  (ONNX Runtime backend)
```

Sizes: worker 599 lines, queue 274, batch 165, Nuke script 338, gizmo 121, ONNX backend about 290, tests about 1,100.

## 2. What works (tested)

Everything in PLAN.md steps 1 to 13: several people into one EXR, crossfaded correction masks, queue with recovery and cancel, command line tool, offline install, ONNX option, watermark, model checksum. Last full test run: smoke, worker 31/31, queue 14/14, batch 5/5, node 24/24, button 17/17 (+2 GUI), onnx 6/6.

## 3. Weaknesses, ranked

Ranked by effect on matte quality and by how sure we are.

| # | Weakness | Evidence | Status |
|---|---|---|---|
| 1 | **The matte is computed at the model's size (short side 900 by default) and enlarged with plain bilinear scaling.** Fine hair and motion blur at 2K/4K are limited by this. | `worker/ma2_worker.py`: `internal_size()`; `to_small()` uses `INTER_AREA`; the write loop uses `cv2.resize(..., INTER_LINEAR)` on the alpha. No refinement step exists. | Confirmed in code. Visible size of the loss: not measured. |
| 2 | **Nuke can never give the model more than HD.** | `nuke/MatAnyone2.gizmo`: `FitHD` reformat before `WriteSrc`. Also `out_size` in `matanyone2_nuke.solve` is capped. | Confirmed. Fixed only by running the command line tool for full size. |
| 3 | **No measurement of matte accuracy.** Tests compare against a saved result or a mask (IoU), never against a true alpha. There is no SAD, MSE, gradient or connectivity error, and no quality regression guard. | `tests/*.py` (IoU, mean difference to `tests/reference.npz`). | Confirmed. This blocks every quality claim. |
| 4 | **Most of the time is not the model.** On a 4K EXR plate: about 0.36 s per frame in the network (measured earlier at 900), but 1.65 s per frame end to end (300-frame run). | PLAN.md steps 8 and 13. | Gap confirmed. Which part (EXR decode, colour conversion, resize, disk) is a hypothesis until profiled. The `Prefetcher` (`depth=2`) already overlaps reading with the model. |
| 5 | **No confidence or failure signal.** The artist cannot see where the matte is unreliable. | No uncertainty output anywhere. Forward and backward passes exist (`plan_passes`) but their disagreement is not kept. | Confirmed gap. |
| 6 | **People are solved one after another and never see each other.** Cost grows with the number of people, and nothing uses "this pixel belongs to someone else". | `solve()` loops over `plans` per person. Cost: PLAN.md ("two people take about twice as long"). | Confirmed. Overlap quality only tested with a made-up case (Step 13): IoU 0.99, no swaps. Real overlap untested. |
| 7 | **Colour input is limited.** Only `srgb`, `linear`, `logc3`; LogC3 uses a fixed matrix; a soft highlight roll-off squeezes values above 0.8 for the model. No OCIO, no LogC4, S-Log3, V-Log, etc. | `COLORSPACES`, `to_srgb`, `highlight_rolloff`, `AWG3_TO_709`. | Confirmed. The original plate is never changed (good) and alpha gets no colour transform (good). |
| 8 | **Alpha is stored as half float and via a 16-bit PNG in between.** | `write_exr` casts to float16; `write_png16` for passes. | Confirmed. Practical loss is probably small (half float steps are about 0.0005 near 1.0). Not measured. |
| 9 | **Mask clean-up is fixed and binary.** `erode`/`dilate` default 10 turn a soft mask into a hard one. | `ma2_worker.py` around lines 345 to 354. | Confirmed. Effect on thin structures (hair) not measured. |
| 10 | **Long-shot drift is unknown.** The model keeps a short memory (5 frames, no long-term memory). Speed and memory stay flat over 300 frames, but quality over time was not measured. | ONNX investigation notes in PLAN.md step 10. | Hypothesis. |
| 11 | **Only a matte comes out.** No clean foreground colour or despill. | Output channels are `matte.<name>` and `A`. | Confirmed gap against the brief. |
| 12 | **Windows only.** Queue locks use `msvcrt`; installer is a `.bat`. | `ma2_queue.py`, `install_windows.bat`. | Confirmed; deliberate scope. |
| 13 | **One queue test failed twice at random** and could not be reproduced. | PLAN.md step 6. | Confirmed as unexplained; mitigated by retries. |
| 14 | **The ONNX backend is not faster** and adds about 290 lines and a fragile dependency pin. | PLAN.md step 10. | Confirmed. Candidate for "keep, optional, frozen". |

Not weaknesses, checked: the pinned PyTorch index and the model download (now checksum-verified); the `.gitignore`; the README.

## 4. Hardware feasibility (RTX 5060 Laptop 8 GB, 16 GB RAM, Nuke 17.1 Non-commercial)

- **GPU:** the current worker peaks at 2.7 GB allocated at size 900 and fits a 3 GB cap at 16 frames (PLAN.md step 12). That leaves about 5 GB for new work. Process size scales with pixel count: 0.63 / 1.24 / 1.85 GB at 480 / 720 / 900 for 16 frames. A size of 1080 or 1440 is likely to fit but has **not been measured**.
- **RAM:** 2.7 GB on a 4K plate. An 8K half-float RGB frame is about 200 MB and float32 about 400 MB, so prefetch depth must be set by plate size. 16 GB is enough if frames stay streamed.
- **Models of the diffusion kind** (for example VideoMaMa, built on Stable Video Diffusion) are likely to be too large for 8 GB at useful sizes. No VRAM figure was found, so this is **unverified**.
- **Nuke Non-commercial:** no compiled third-party plugins and no render above HD. Everything model-related stays in the external worker. Full-resolution work belongs in the command line tool.
- **CPU fallback:** works (about 3 to 5 s per frame at 480 to 720). A new refinement step needs a CPU path too.

## 5. Open questions for the next phases

1. How much quality is lost by working at 900 and enlarging? (Needs ground truth. See the benchmark plan in `IMPROVEMENT_ROADMAP.md`.)
2. Where do the 1.3 s per frame outside the network go?
3. Can the forward/backward disagreement serve as a useful confidence map?
4. Which newer models can run in 8 GB and may be redistributed?
