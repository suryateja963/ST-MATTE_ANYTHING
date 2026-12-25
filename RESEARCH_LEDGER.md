# Research ledger

Every entry has a source and a status. "Not verified" means a search result mentioned it and no primary document was read. Nothing here is a benchmark we ran unless it says so. Searched in December 2026.

| Model | What the source says | Source | Weights | Licence | Status |
|---|---|---|---|---|---|
| **MatAnyone 2** (current) | CVPR 2026. Learned quality evaluator, VMReal dataset (about 28K real clips, 2.4M frames), reference-frame strategy for long-range cues. Claims best results on synthetic and real benchmarks (published, not re-run by us). arXiv 2512.11782, first submitted 12 Dec 2025. | [arXiv](https://arxiv.org/abs/2512.11782), [CVPR page](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_MatAnyone_2_Scaling_Video_Matting_via_a_Learned_Quality_Evaluator_CVPR_2026_paper.html), [project](https://pq-yang.github.io/projects/MatAnyone2) | public, in use | S-Lab License 1.0 (non-commercial); a third-party page says the same. Paper text is CC BY 4.0. | In use. Own speed and memory measured (PLAN.md). |
| **MatAnyone** (v1) | CVPR 2025, arXiv 2501.14677. | [arXiv](https://arxiv.org/abs/2501.14677) | not checked | not checked | Predecessor only. |
| **SAM 3** (Meta) | Released 19 Nov 2025. Finds, segments and tracks objects in images and video from text or visual prompts. A paper note says videos up to 30 s, near real time for about 5 objects. Segmentation, not matting: edges are hard masks. | [Meta](https://ai.meta.com/blog/segment-anything-model-3/), [paper](https://arxiv.org/abs/2511.16719), [repo](https://github.com/facebookresearch/sam3) | public | "SAM License" (custom). **Text not read.** | Possible source of **masks** for the `masks` input. Not a matte. Licence must be read first. |
| **VideoMaMa** | Mask-guided video matting using a video diffusion prior (Stable Video Diffusion based). CVPR 2026, arXiv 2601.14255. | [arXiv](https://arxiv.org/abs/2601.14255), [model card](https://huggingface.co/SammyLim/VideoMaMa/blob/main/README.md) | on Hugging Face | Model card lists the Stability AI Community License (second-hand; check the card and its terms). | VRAM and speed **not found**. Probably heavy for 8 GB. Not verified. |
| **Generative Video Matting (GVM)** | Diffusion-based, derived from Stable Video Diffusion. arXiv 2508.07905. | [arXiv](https://arxiv.org/abs/2508.07905) | not confirmed | not checked | Not verified. |
| **Matting Anything 2 (MAM2)** | ICLR 2026. Built on SAM 2 with a LoRA-tuned image encoder; point, box or mask prompts. | [ICLR page](https://www.iclr.cc/virtual/2026/poster/10011386) | repo and weights **not confirmed** | not checked | Not verified. |
| **SAM2Matting** | A Hugging Face repo exists (FudanCVL/SAM2Matting). One search result gave an arXiv ID that looks wrong for its date. | [HF](https://huggingface.co/FudanCVL/SAM2Matting/tree/main) | listed | not checked | Not verified. Do not rely on it. |
| **Robust Video Matting (RVM)** | Real-time, no mask needed, older and lower quality on fine detail. | [repo mirror](https://cdn.jsdelivr.net/gh/peterl1n/robustvideomatting@master/README.md) | public | GPL-3.0 (re-released Sept 2021) | Licence verified second-hand. A fast fallback candidate only. |
| **Matting Anything (MAM, image)** | SHI Labs, image matting from SAM. | [repo](https://github.com/SHI-Labs/Matting-Anything) | public | not shown | Image only. |
| ViTMatte, MaGGIe | A search returned no licence text for either. | - | - | - | Licence **not verified**. |

Newer findings, with licences checked at the source: [MODEL_COMPARISON.md](MODEL_COMPARISON.md) (25 December 2026).

## Gaps to close before any model decision

- Read the actual licence files (SAM License; the VideoMaMa licence chain; MAM2; RVM) before planning any use.
- Find VRAM and speed from each official README or paper, then **measure on this machine**. No number above is ours except for MatAnyone 2.
- Check which datasets with true alpha are allowed to be used (VideoMatte240K and others: not yet checked).
- A model is only worth switching to if it beats MatAnyone 2 on our benchmark (see `IMPROVEMENT_ROADMAP.md`), fits 8 GB, and the licence suits the use.
