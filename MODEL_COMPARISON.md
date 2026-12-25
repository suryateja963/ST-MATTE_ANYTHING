# Model comparison: better hair and sheer cloth

Looked up on 25 December 2026, from the projects' own pages and licence files. **Nothing here has been downloaded or run on this computer yet.** Speeds and quality claims are the authors' unless it says otherwise. The computer has an RTX 5060 Laptop with 8 GB.

| Model | What it is | Download | GPU memory (as published) | Licence | Fits this plugin? |
|---|---|---|---|---|---|
| **MatAnyone 2** (used now) | Video, mask on one frame | 141 MB | 5.5 GB at 1080p, 80 GB at 4K; measured here 2.7 to 3 GB at size 900 | S-Lab 1.0, non-commercial | In use |
| **[MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E)** | Faster follow-up from the same group | 126 MB | 1.1 GB at 1080p, 3.2 GB at 4K | S-Lab 1.0, non-commercial | **Very well.** Same way of calling it. Could run at full 4K instead of size 900 |
| **[CorridorKey 2.0](https://github.com/nikopueringer/CorridorKey2.0)** | Green and blue screen only. Takes a hint matte, gives alpha and clean foreground colour | about 5 GB in 4 models | Its own table lists 8 GB cards up to 4K, with short time windows | Based on CC BY-NC-SA 4.0 with extra terms; its helper models have their own | **Well, as a second step** after the current solve. Needs its own Python environment |
| **[ViTMatte](https://github.com/hustvl/ViTMatte)** small | One picture at a time, needs a map of the unsure areas (trimap) | 103 MB | Not published for 4K; would need tiles | Code MIT, weights Apache 2.0 | Possible as an edge pass. May flicker |
| **[MEMatte](https://github.com/linyiheng123/MEMatte)** | Like ViTMatte, made for large pictures | not checked | Authors: 88% less than ViTMatte | Code MIT; weights not stated separately | Possible, but needs detectron2, which is hard to install on Windows |
| **[BiRefNet matting](https://github.com/ZhengPeng7/BiRefNet)** | One picture at a time, no mask | 0.4 to 0.9 GB | about 3.5 GB at 1024 | MIT | Poor: cannot be told which person |
| **[SDMatte](https://github.com/vivoCameraResearch/SDMatte)** | Diffusion, one picture at a time | 12 GB | not published | MIT | Poor: too large |
| **[VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa)** | Video diffusion, needs a mask for every frame | 6 GB plus Stable Video Diffusion | not checked | Code CC BY-NC 4.0, weights Stability AI Community | Doubtful on 8 GB |
| **[GVM](https://github.com/aim-uofa/GVM)** | Video diffusion, no mask | not checked | CorridorKey's first version quoted about 80 GB | BSD 2-clause for academic use | No |

## What the sources say about quality

- **MatAnyone-E:** the authors claim quality *comparable to* MatAnyone 2, not better, and better thin hair at 4K. The hope is that running at full size keeps strands that size 900 loses. Against that: running MatAnyone 2 at 1440 gave no overall gain here (see `BENCHMARKS.md`).
- **CorridorKey 2.0:** an [independent review](https://www.compositingacademy.com/blog_corridor_key_20) by a film compositor found it better overall than Nuke's IBK on hair and motion blur, with much less colour contamination. IBK still won on the very finest hair, and a dark, shadowed screen flickered. Only for green and blue screens: it would not help outdoor shots.
- **MatAnyone 2 against GVM:** the MatAnyone 2 authors report sharper hair than GVM.
- **Sheer cloth:** no source gave a measured result we could rely on for sheer cloth in video.

## Licence notes

- MatAnyone-E: the same terms as now.
- CorridorKey 2.0: free to use, also on commercial projects, for organisations under 20 million US dollars a year. Anything released that builds on it must be free, under the same licence and keep its name. So this repository would only *call* a copy that the user installs, never include it.
- CorridorKey says its MoGe-2 helper is MIT. Microsoft moved those weights on 11 December 2026 and now lists them as CC BY-NC-SA 4.0 (non-commercial). Fine for learning, but the project's own notice is out of date.

## Plan

1. **Try MatAnyone-E first.** Small download, same licence, little code. Run the existing quality tests and the private shots at size 900, 1440 and full 4K, against MatAnyone 2.
2. **Then CorridorKey 2.0** on the green-screen shots, with the plugin's matte as the hint.
3. **ViTMatte on edges** only if both disappoint, for shots without a screen.

A model is added only if it clearly beats the current one on hair, without new flicker, on this card. It would be a choice in the node, never a silent change.
