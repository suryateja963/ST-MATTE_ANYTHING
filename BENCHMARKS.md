# Benchmarks

All numbers on this page come from `benchmarks/run_baseline.py` (synthetic shots with an exact alpha, `benchmarks/synth.py`) run on the current pipeline (commit before Phase P1), process size 900, 24 frames per case, RTX 5060 Laptop 8 GB. Raw results: `benchmarks/results/*.json`. Nothing here uses private footage.

**How to read it.** SAD, MSE, edge SAD and temporal error are x1000 of the mean per-pixel alpha error (lower is better). Edge SAD is measured only in a band around the partly transparent pixels. "Resolution floor" is the edge SAD you would get even with a perfect model that works at size 900 and is enlarged bilinearly (the truth shrunk and enlarged again): it is the part of the error that only more resolution can remove. Boundary F1 is higher-is-better. Temporal error is the error of the frame-to-frame change of alpha near edges, so smoothing cannot hide a wrong matte. Connectivity and MSE are in the JSON files.

**Limits of this test.** The figure is a drawn, stylised person (not a photograph); backgrounds are procedural; the "truth" for sheer and glass cases is the layer alpha we drew; the mask given on frame 0 is the exact truth thresholded (an artist's mask will be rougher). It measures how the pipeline treats thin structures, soft edges and transparency; it does not predict scores on real people.

## 1080p (1920x1080), 24 frames

| case | SAD | edge SAD | resolution floor (edge SAD) | gradient err | boundary F1 | temporal err | worst-frame IoU | s/frame |
|---|---|---|---|---|---|---|---|---|
| hair | 5.4 | 70 | 24 | 0.03 | 0.872 | 66 | 0.99 | 0.77 |
| hair_light | 6.3 | 81 | 24 | 0.04 | 0.804 | 76 | 0.99 | 0.74 |
| motion_blur | 10.4 | 91 | 8 | 0.04 | 0.559 | 97 | 0.96 | 0.76 |
| defocus | 9.4 | 71 | 1 | 0.01 | 0.673 | 28 | 0.98 | 0.73 |
| sheer | 43.7 | 332 | 19 | 0.09 | 0.792 | 71 | 0.79 | 0.73 |
| glass | 22.9 | 225 | 19 | 0.07 | 0.809 | 71 | 0.91 | 0.76 |
| dark_on_dark | 7.5 | 97 | 24 | 0.06 | 0.731 | 89 | 0.98 | 0.75 |
| grain_jpeg | 6.8 | 86 | 24 | 0.06 | 0.806 | 85 | 0.98 | 0.83 |
| overlap (A) | 28.9 | 107 | 27 | 0.09 | 0.765 | 142 | 0.17 | 1.07 |
| overlap (B) | 23.5 | 112 | 25 | 0.10 | 0.714 | 130 | 0.87 | 1.07 |
| reenter | 4.4 | 67 | 24 | 0.02 | 0.880 | 68 | 0.99 | 0.81 |
| reenter_fix | 4.5 | 68 | 24 | 0.02 | 0.880 | 69 | 0.99 | 0.97 |

Identity swaps in the overlap case (frames where a person's matte sits on the other person): **2**.

## 4K (4096x2160), 24 frames, same process size 900

| case | SAD | edge SAD | resolution floor (edge SAD) | gradient err | boundary F1 | temporal err | worst-frame IoU | s/frame |
|---|---|---|---|---|---|---|---|---|
| hair | 6.4 | 90 | 42 | 0.06 | 0.844 | 90 | 0.99 | 1.35 |
| motion_blur | 10.8 | 97 | 13 | 0.02 | 0.565 | 103 | 0.94 | 1.25 |
| sheer | 40.7 | 338 | 31 | 0.08 | 0.792 | 83 | 0.79 | 1.09 |
| dark_on_dark | 9.0 | 126 | 42 | 0.11 | 0.624 | 117 | 0.98 | 1.06 |

## What the baseline shows

1. **Resolution is a real part of the error at 4K.** Hair edge SAD is 90 at 4K against 70 at 1080p, and the resolution floor rises from 24 to 42. Even so, about half of the error is not resolution: see the picture below, where the model fills dense hair with a solid shape.
2. **Sheer and glass layers are the worst cases** (edge SAD 330 and 225, worst-frame IoU 0.79 and 0.91). The model treats a 30% transparent cape mostly as background.
3. **Overlapping people fail.** Person A's worst-frame IoU is 0.17 and there are identity swaps, although the two people wear different shirts. This agrees with the audit: people are solved one after another and never see each other.
4. **Leaving and re-entering worked** in this test (no false matte while away, IoU 0.99 after return), with or without a correction mask. The person returns looking the same; a real shot may be harder.
5. **Motion blur** has the lowest boundary F1 (0.53 to 0.57): blurred edges are placed correctly in the middle but the soft ramp is not reproduced.
6. Grain and JPEG damage, dark-on-dark and defocus cost little compared with the clean hair case.

![hair at 4K: plate, true alpha, current result, error](docs/benchmark/hair_4k_crop.png)

## Where the time goes (profile, `--profile`)

One private 4K LogC3 EXR plate, one person, 24 frames, process size 900 (numbers only; footage stays local). Total 45.8 s:

| stage | seconds | note |
|---|---|---|
| colour conversion (LogC3 to sRGB, full size, on the CPU) | 34.1 | runs on the loader thread; the GPU waited **30.9 s** for frames |
| EXR decode | 4.6 | |
| network | 2.8 | plus 1.3 s copying the result to the CPU |
| EXR write | 1.2 | |
| `empty_cache` | 0.5 | |
| resize to model size, pass files, blending | 0.8 | |

So on a 4K plate **about three quarters of the run is colour conversion on a single CPU thread**, not the model. This is the first change in Phase P1.

### After change P1.1 (colour conversion in bands on several threads, two loader threads)

Same plate, same job, 24 frames:

| | before | after |
|---|---|---|
| total | 45.8 s | **21.5 s** (2.1 times faster) |
| colour conversion (sum over threads) | 34.1 s | 11.5 s |
| GPU waiting for the next frame | 30.9 s | 1.0 s |
| matte output | | **identical to the old pipeline, largest pixel difference 0.000000** over all 24 frames |

The colour maths is the same function, run on bands of 64 rows on up to 8 threads (checked bit-identical on random LogC3 and linear data), and the highlight roll-off now computes its exponential only for pixels above 0.8 (also identical). The run is now limited by the GPU and a fixed start-up cost (model load and warm-up, about 10 s).

## Phase P2.1: edge refinement (`refine_edges`)

Full pipeline, off (baseline) against on, same shots, process size 900.

### 4K (4096x2160), 24 frames

| case | edge SAD | boundary F1 | temporal err | gradient err |
|---|---|---|---|---|
| hair | 90.2 -> 83.0 | 0.844 -> 0.876 | 90.4 -> 77.5 | 0.056 -> 0.049 |
| motion_blur | 97.0 -> 94.5 | 0.565 -> 0.605 | 103.1 -> 99.3 | 0.022 -> 0.019 |
| sheer | 338.3 -> 333.9 | 0.792 -> 0.828 | 83.0 -> 74.7 | 0.080 -> 0.072 |
| dark_on_dark | 125.7 -> 122.4 | 0.624 -> 0.632 | 116.8 -> 108.9 | 0.106 -> 0.096 |

### 1080p, 24 frames

| case | edge SAD | boundary F1 | temporal err | gradient err |
|---|---|---|---|---|
| hair | 70.3 -> 65.4 | 0.872 -> 0.902 | 66.5 -> 57.2 | 0.028 -> 0.026 |
| hair_light | 81.0 -> 75.9 | 0.804 -> 0.830 | 76.3 -> 67.9 | 0.041 -> 0.038 |
| motion_blur | 90.7 -> 88.6 | 0.559 -> 0.573 | 97.4 -> 94.3 | 0.039 -> 0.035 |
| sheer | 332.3 -> 329.4 | 0.792 -> 0.828 | 71.5 -> 65.5 | 0.085 -> 0.078 |
| glass | 224.5 -> 221.2 | 0.809 -> 0.833 | 71.4 -> 64.8 | 0.068 -> 0.064 |
| dark_on_dark | 96.7 -> 94.0 | 0.731 -> 0.743 | 88.6 -> 82.7 | 0.061 -> 0.056 |
| grain_jpeg | 85.8 -> 87.4 | 0.806 -> 0.825 | 84.9 -> 87.1 | 0.056 -> 0.061 |

It helps in every case but one: with **film grain and JPEG damage at 1080p it is slightly worse** (the filter follows the noise). **The gain is small.** It does not bring back hair strands the model never found, and it does nothing real for sheer cloth or glass. It costs about 0.3 s per person per 4K frame plus reading the plate again. It is off by default.

### Tried and dropped: a larger process size

On six 4K cases (8 frames), size 1440 against 900 changed the average edge SAD from 153.4 to 155.4 (no gain overall: better on hair, worse on motion blur), used **7.8 GB** of the 8 GB card and ran about **10 times slower**. Raw numbers: `benchmarks/results/refine_2160p.json`.

### Tried, not added: a second full-resolution pass on edge tiles

The first matte (size 900) is made as usual. Square tiles along its soft edge are then matted again at native resolution, and blended back into the edge band only. Four 4K cases (hair, hair_light, sheer, dark_on_dark), 12 frames, averages:

| method | edge SAD | gradient error | boundary F1 | temporal error |
|---|---|---|---|---|
| first pass | 163.4 | 0.083 | 0.749 | 103.6 |
| + guided filter (`refine_edges`) | 158.0 | 0.074 | 0.775 | 94.4 |
| + 768 tiles + guided filter | 152.8 | 0.066 | 0.787 | 88.9 |
| + 1280 tiles + guided filter | 152.5 | 0.064 | 0.786 | 87.1 |

Edge SAD per case, guided filter alone against 1280 tiles + guided filter: hair 83.5 -> 78.0, hair_light 90.0 -> 84.7, dark_on_dark 124.4 -> 117.1, sheer 334.1 -> 330.3.

- It is better than the guided filter on all four, but **only by 1 to 7 percent on edge SAD**. It does **not** fix sheer cloth, and most lost hair strands stay lost.
- **Cost:** about 4.5 s per 4K frame per person with 1280 tiles (4 tiles), about 8 s with 768 tiles, against 0.3 s for the guided filter. These times include a separate worker start and model load per tile, so an in-process version would be faster; that was not measured.
- Not added to the plugin. Synthetic shots only; real hair may behave differently.
- Script: `benchmarks/exp_tiles.py`; numbers: `benchmarks/results/tiles_2160p.json`.

![hair at 4K: plate, truth, first pass, guided filter, tiles + guided filter](docs/benchmark/tiles_4k_crop.png)

## Phase P1.2: uncertainty map (`uncertainty`)

A "wrong pixel" is one where the matte differs from the truth by more than 0.25. The score is the chance that a wrong pixel is ranked above a right one (AUC: 0.5 is useless, 1 is perfect). 1080p, 16 frames.

| case | share of wrong pixels | softness 4a(1-a) | frame-to-frame jitter | mirrored + reverse solves (3 times the time) |
|---|---|---|---|---|
| hair | 0.010 | 0.79 | 0.75 | 0.82 |
| sheer | 0.171 | 0.45 | 0.45 | 0.45 |
| glass | 0.084 | 0.56 | 0.56 | 0.61 |
| motion_blur | 0.042 | 0.87 | 0.79 | 0.91 |
| overlap | 0.098 | 0.57 | 0.64 | 0.60 |
| dark_on_dark | 0.028 | 0.82 | 0.79 | 0.84 |

- Comparing extra solves (the roadmap idea) is **not worth it**: at best a little better than softness, which is free. The roadmap also said forward and backward passes already exist; they only overlap inside the short blend window between two correction masks.
- For two people, "both mattes claim this pixel" is far better: on the crossing case softness scores 0.57, the conflict signal 0.87, the larger of the two **0.91**, finding 63% of the wrong pixels in the 10% it flags most.
- The channel is therefore the larger of softness and conflict. It costs nothing.
- **It cannot see confident mistakes.** On the sheer cape (AUC about 0.45) the model is sure the cape is background and is wrong. A dark map does not mean "correct".

## Phase P2.3: preparing the artist's mask (`keep_outline`)

The worker always dilates the mask by 10 pixels and erodes it by 10, as the official script does. That closes pinholes but also bridges real gaps along the outline. Alternatives were tried at 1080p, 6 frames, five cases (hair, hair_light, motion_blur, dark_on_dark, sheer), on masks an artist might deliver: exact, drawn too wide, drawn too narrow, soft-edged, and exact with pinholes.

Average change against the current setting (negative is better), two random seeds:

| mask | method | edge SAD | gradient error | temporal error | better in | worst case (edge SAD) |
|---|---|---|---|---|---|---|
| exact | no clean-up | -3.3% | -3.7% | -1.9% | 8 of 10 | +2.6% |
| exact | **fill pinholes only** | -2.8% | -2.8% | -1.6% | 8 of 10 | +2.7% |
| too wide | no clean-up | -0.5% | -1.6% | -0.6% | 8 of 10 | +0.6% |
| too wide | **fill pinholes only** | -0.5% | -1.6% | -0.6% | 8 of 10 | +0.6% |
| with pinholes | no clean-up | -5.1% | **+12.1%** | +2.4% | 8 of 10 | +9.0% |
| with pinholes | **fill pinholes only** | -2.8% | -3.6% | -1.7% | 8 of 10 | +2.4% |

- **Added as an option, off by default:** `keep_outline` fills only pinholes and leaves the outline alone. The gain is small and it costs no time. It is slightly worse with heavy motion blur (up to 2.7%).
- **Shrinking the mask** by 10 pixels at process size lowers edge SAD by about 6% when the mask is too wide (up to 14%), but can make an accurate mask clearly worse (up to 12% with motion blur). So it is advice in the README, not a default.
- **Keeping soft mask edges** (the network accepts them) gave no reliable gain: 1.1% better on soft masks, 1.6% worse on wide ones. Not added.
- Limits: drawn figures, 1080p only, one mask frame. Script: `benchmarks/exp_mask.py`; numbers: `benchmarks/results/mask_1080p.json`.

## Full-size mattes from Nuke

Drawn 4096x2160 shots with a known alpha, 5 frames, process size 900 (`benchmarks/exp_fullsize.py`). "HD" is the matte solved from an HD plate and enlarged to 4K; "full" is solved from the 4K files. Edge SAD (lower is better) and boundary F1 (higher is better):

| Shot | HD | HD + refine edges | full | full + refine edges |
|---|---|---|---|---|
| hair | 96.8 / 0.801 | 88.4 / 0.853 | 93.7 / 0.828 | **86.3 / 0.860** |
| motion blur | 212.5 / 0.202 | **210.9** / 0.217 | 214.5 / 0.221 | 212.9 / **0.232** |
| dark on dark | 129.2 / 0.581 | **124.1 / 0.614** | 135.0 / 0.582 | 131.2 / 0.590 |

On one private 4096x2312 shot with an artist's matte (3 frames scored, refine edges on): 138.2 / 0.488 at HD, 140.1 / 0.483 at full size. So the option gives full-size files, not visibly better edges.
