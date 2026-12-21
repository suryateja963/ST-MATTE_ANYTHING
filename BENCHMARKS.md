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
