# Improvement roadmap and baseline benchmark plan

Status: **proposal, awaiting approval.** Nothing below is implemented. Each phase can be stopped or rolled back on its own. Order is chosen so that measurement comes before any change, and cheap, low-risk work comes before research-heavy work.

Rules for every phase: measure before and after on the same inputs; keep the existing output format (`matte.<name>`, `A`, half-float EXR) unless a change is flagged and migrated; keep a switch that restores the old behaviour; no private footage or model weights in the repository; do not call a test passed unless it ran.

## Priority list

| Priority | Item | Why | Risk | Expected benefit | Weakness # |
|---|---|---|---|---|---|
| P0 | **Baseline: quality harness with true alpha, and a stage-by-stage profile** | Nothing else can be judged without it. | Low | Makes every later claim checkable | 3, 4 |
| P1 | **Find and fix the time outside the network** (decode, colour, resize, disk) | 1.3 of 1.65 s per frame on 4K is not the network. | Low | Possibly 2 to 3 times faster on 4K. Only if profiling agrees. | 4 |
| P1 | **Confidence map from forward/backward disagreement**, saved as an extra channel | Free signal already computed; tells the artist where to add a correction frame. | Low | Artist control, failure detection | 5 |
| P2 | **High-resolution alpha refinement** (edge-aware upsampling guided by the plate, in tiles around uncertain edges only) | Largest expected quality gain at 2K and above. | Medium: can add halos or crawl; must beat plain bilinear on the harness or it is dropped. | Hair and motion blur at full resolution | 1 |
| P2 | **Larger process size where memory allows** (measure 1080, 1440) | May be the simplest quality gain. | Low | Detail, more VRAM | 1 |
| P2 | **Soft-mask-aware preprocessing** (less binary erode/dilate on thin structures) | Cheap test of the current fixed 10-pixel setting. | Low | Hair at mask edges | 9 |
| P3 | **Colour: OCIO-based input transforms, more log formats** | Correct input for non-ARRI plates. | Medium (new dependency, licence check) | Fewer wrong-looking mattes on other cameras | 7 |
| P3 | **Nuke artist workflow**: before/after, matte overlay, per-person controls, time estimate | Feasibility has to be proven under Non-commercial limits first. | Medium | Usability | - |
| P3 | **Model adapter interface** so another model can be added without touching the queue or Nuke code | Prepares for P4 and removes lock-in. | Low | Maintainability | 14 |
| P4 | **Evaluate other models** (see `RESEARCH_LEDGER.md`): only if licence, 8 GB and the harness agree | Possible quality jump, but uncertain. | High | Unknown | - |
| P4 | **Foreground colour estimate / despill channel** | Useful for compositing, new output channel. | Medium | Compositor convenience | 11 |
| P5 | Installer diagnostics ("doctor" command), uninstall notes, licence inventory, `KNOWN_LIMITATIONS.md` | Reliability and legal clarity. | Low | Fewer install problems | 12, 13 |

Not planned unless you ask: Linux/macOS, cloud, TensorRT (ONNX was not faster; TensorRT is untested and NVIDIA-only), a graphical installer (feasibility note only).

## Phases (matches the brief)

1. **Audit and baseline** (this document and `PROJECT_AUDIT.md`). Done once the baseline in section "Baseline benchmark" is run.
2. **Research** (`RESEARCH_LEDGER.md`, `MODEL_COMPARISON.md`): read primary licence files, collect published numbers, try only what fits 8 GB.
3. **Architecture proposal** (`ARCHITECTURE.md`): split `ma2_worker.py` (599 lines) into image I/O and colour, the model adapter, the pass planner and the writer, with the standalone CLI and job file unchanged.
4. to 6. **Quality, temporal, high-resolution** experiments, each judged on the harness.
7. **Nuke workflow**, after a feasibility test of each feature.
8. **Performance**: profile first, optimise only what the profile shows.
9. **Reliability and install.**
10. **Full regression run and documentation.**

Each phase ends with: problem, evidence, change, files touched, tests run, before/after numbers, limits, rollback (a Git tag before the phase and a setting that restores old behaviour).

## Baseline benchmark plan

### A. Speed and memory profile (private plates stay local)
- Instrument the worker with a timer around: EXR/PNG decode, colour conversion, resize, tensor transfer, network, mask handling, PNG pass write, blend, EXR write. Off by default; on with `--profile`.
- Cases: 1080p PNG, 2K and 4K EXR, one person; size 480/720/900/1080/1440 where memory allows; CPU on one short case.
- Record: seconds per frame per stage, GPU use and memory (`nvidia-smi` sampling), process RAM peak, disk throughput. Three runs each, report the median.

### B. Matte quality with true alpha
There is no ground-truth alpha in the repository, and the footage has none. Plan:
1. **Synthetic test set made here** (no licence problem, no private data): known alpha for hair-like thin strands, soft and motion-blurred edges, semi-transparent cloth, glass-like objects and smoke-like layers, composited over real backgrounds of our own choosing, with film-grain and compression added. The truth is exact by construction. Weak point: synthetic, so it will not prove performance on real people.
2. **Public datasets with alpha**: candidates (VideoMatte240K, VM108/VM800, VMReal, others) must have their licence and download terms read first. None is assumed usable.
3. **Metrics** (on the alpha, with trimap-free computation over the whole frame and over an edge band): SAD, MSE, gradient error, connectivity error, boundary F-score; temporal: error of frame-to-frame alpha change against the true change (so a blurred matte cannot score well); identity: per-person IoU and swap count for multi-person cases.
4. **Cases**: single person; hair; motion blur; two overlapping people; person leaves and returns (with a mask given per person); 300-frame drift; 1080p, 2K, 4K versions of the same content.
5. **Outputs**: a table in `BENCHMARKS.md`, side-by-side pictures (matte, error map) in `docs/benchmark/` for synthetic data only, and a list of failure cases. Real footage results are kept local and only summarised as numbers.

### C. Regression guard
After the baseline exists, a small fixed subset (a few seconds on the synthetic set) becomes a test with tolerances, so a later change cannot silently lower quality.

### D. Reproducibility
Fixed seeds for the synthetic generator, versions of Python, PyTorch, driver and the model checksum recorded with every result, results stored as JSON next to the table.

## What I need from you before Phase 2 onward

1. Approve the priority order, or change it.
2. Tell me if full-resolution (2K to 4K) quality, or speed, matters more for your shots, since P1 and P2 pull in different directions.
3. Approve building the synthetic ground-truth set (about a day of work in this project, no private data).
