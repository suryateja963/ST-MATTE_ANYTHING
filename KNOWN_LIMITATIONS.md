# Known limitations

What this plugin does badly, cannot do, or has not been tested on. Numbers and methods are in [BENCHMARKS.md](BENCHMARKS.md). Most quality numbers come from drawn figures with a known true alpha. Seven real shots were also checked, against approximate references, so your shots can be better or worse.

## Matte quality

- **Hair:** dense hair comes out close to solid and fine loose strands are mostly lost. "refine edges" helps a little.
- **Sheer cloth and glass** are the weakest cases. The model treats them as solid or as background, and it is confident when it is wrong.
- **People who cross each other** can be mixed up: in the drawn crossing test the two mattes swapped for some frames. Each person is solved separately and does not know about the others. Add mask frames before and after the crossing.
- **Where two people touch**, the alpha can keep a faint see-through line if a fast, blurred limb is at the contact, because both mattes stop short of the shared edge. At slower contacts the line is almost gone.
- **Heavy motion blur** has high edge error, and "keep mask outline" makes it slightly worse.
- **Grain with JPEG damage:** "refine edges" can make the edge slightly worse.
- **The uncertainty channel cannot see confident mistakes.** A dark area does not prove the matte is right.
- **Long shots:** speed and memory stayed flat over 300 frames. Whether quality drifts over time was not measured.

## Resolution

- The model works at the "process size" (short side, 900 by default in Nuke) and the matte is enlarged to the output size. 1440 gave no overall gain, used 7.8 GB and was about 10 times slower.
- **From Nuke, plates above HD are solved at HD** (1920x1080) unless you tick "full-size mattes". That option needs the plate to come straight from a Read of an EXR, PNG, JPG or TIFF sequence, in a colour format the worker knows; grades, retimes and other nodes in between are refused. Nuke Non-commercial still renders at most HD, but the full-size EXR mattes are in the cache folder.
- **Full-size mattes are not much more detailed.** The model works at the process size either way. In tests at 4K the edges were between about 2% better and 6% worse than an HD matte with "refine edges", enlarged.

## Colour

- Input can be sRGB, linear, ARRI LogC3 (EI 800) or LogC4, Sony S-Log3 (S-Gamut3.Cine or S-Gamut3), Panasonic V-Log or RED Log3G10. Other camera formats (Canon Log, Blackmagic, DaVinci Intermediate and so on) must be converted first; in Nuke, a Read node set to the right colour space does that. There is no OCIO support in the worker.
- The camera formulas were checked against OpenColorIO and on made-up log plates, not on real footage from those cameras (LogC3 was). They expect full-range values; a video-range ("legal") file must be expanded first.

## Output

- Clean edge colour and spill removal are in the Nuke node only. The command line tool writes mattes only.
- **"clean edge colour" borrows colour from nearby**, so thin hair right beside skin or bright clothes can pick up a faint tint of them.
- **"remove spill" cannot tell spill from real green** (or blue): clothes and props of that colour go dull. "strong" can turn yellow towards orange.

## Computer

- Windows only. The Nuke node needs an NVIDIA GPU. About 4 GB of GPU memory is comfortable at size 900; 2 GB was not enough. The command line tool can run on the CPU at roughly 3 to 5 s per frame.
- Tested on one computer: Windows 11, RTX 5060 Laptop 8 GB, 16 GB RAM, Nuke 17.1 Non-commercial. Other Nuke versions, other NVIDIA cards, a licensed Nuke and render farms are untested.
- Solves run one at a time. Several people take proportionally longer.
- The optional ONNX backend is not faster than PyTorch and uses more GPU memory.

## Not tested yet

- Pressing the buttons by hand (they are tested by script).
- A real shot with a person who leaves and returns. (Overlapping people were tested on two real shots only.)

## Use

- **Non-commercial only**, because of the model's licence and this repository's own. See [LICENSE_INVENTORY.md](LICENSE_INVENTORY.md).
