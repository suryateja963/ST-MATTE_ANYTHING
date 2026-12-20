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
| Plates | Larger than HD are scaled down for solving |
| Process size | Default 900 on an 8 GB GPU. 1080 is far slower |
| Batch | Queue inside Nuke and a command line tool, sharing one job format |
| Cache | `C:/matanyone2_cache` |

## Where things stand

| Part | State |
|---|---|
| Worker: one person, one mask on any frame | Works on an RTX 5060 Laptop (8 GB) |
| Installer, pinned versions, portable paths | Done |
| Nuke node built by Python | **Fails in Non-commercial.** To be replaced in Step 2 |
| Everything else below | Not started |

## Limits that shape the design

- Python gets about 10 node lookups per script run in Non-commercial, then Nuke returns `None`. So the node ships as a `.gizmo` text file and each button stays under 10 lookups. Tested in terminal mode only.
- Non-commercial refuses to render above 1920x1080, so final output from Nuke is at most HD. The command line tool has no such limit.
- Solving two people takes about twice as long as one. Correction masks add more time.
- The model expects sRGB images, not linear.
- MatAnyone2 is under S-Lab License 1.0: non-commercial use only.

## Design

```
Nuke node --Solve--> job folder (job.json) --> queue --> worker (GPU)
    ^                                                       |
    +------------- multichannel matte sequence <------------+

Command line tool --> same job folders and queue, no Nuke needed
```

**Masks.** Draw each person's Roto into its own layer (for example `personA.a`, `personB.a`) and connect the result to `masks`. The node reads the layer list from that input, so any number of people works. With no named layers, the plain alpha is one person.

**Mattes.** The worker writes one EXR per frame with a `matte.<name>` channel per person plus a combined alpha. One Read node loads them however many people there are.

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
| `nuke/MatAnyone2.gizmo` | The node | New |
| `nuke/matanyone2_nuke.py` | Button actions | Rewrite |
| `nuke/menu.py` | Menu entry | Small edit |
| `worker/ma2_worker.py` | Runs the model | Extend |
| `worker/ma2_queue.py` | Runs jobs one at a time | New |
| `worker/ma2_batch.py` | Command line tool | New |
| `tests/` | Smoke and feature tests | New |

## Steps

Each step ends with checks that must pass before the next starts.

### 1. Test harness
Turn the manual tests into `tests/smoke_test.py`, using the sample clip in `MatAnyone2/inputs`.

- [ ] One command runs the worker and checks frame count, size and alpha coverage.

### 2. Prove the node design in Nuke's normal window
The riskiest part, so it comes first. Build a minimal `.gizmo` as plain text (saving from Non-commercial encrypts it) with one button, one inner Write and one inner Read.

- [ ] Loads in a script with more than 20 nodes.
- [ ] The button works repeatedly without hitting the lookup limit.
- [ ] Lists the mask layers on its input.
- [ ] Reads a multichannel EXR written outside Nuke.

If any of these fails, stop and revise the design.

### 3. Worker
- [ ] Reads `job.json`; old command line options still work.
- [ ] Writes multichannel EXR (adds an EXR library to `requirements.txt`).
- [ ] Solves several people, one at a time.
- [ ] Correction masks: solves both ways from each mask and blends where they meet, with no visible jump.
- [ ] Reads the next frame while the GPU works.
- [ ] Stops with a clear message on an empty mask, a missing frame or low disk space.
- [ ] Checks that every file was written.
- [ ] Removes or marks partial output after a cancel or crash.

### 4. The full node
Inputs `src` and `masks`; scale-down to HD for larger plates; a pass-through until a result is loaded.

- [ ] An unsolved node leaves the plate unchanged.
- [ ] Each person's matte appears in its own channel, and the combined alpha is correct.

### 5. Buttons

| Button | Action |
|---|---|
| Add mask frame | Records the current frame as a correction mask |
| Solve | Checks the setup, writes frames, masks and `job.json`, queues the job |
| Cancel | Stops this node's job |
| Load result | Loads a finished solve, including after restarting Nuke |
| Open cache | Opens the job folder |
| Clear cache | Deletes this node's old job folders after confirmation |

- [ ] Solve reports a missing Python, model or GPU, or low disk space, before rendering.
- [ ] The plate is written in sRGB, set explicitly on the Write node.
- [ ] Every button works in a large script.

Nuke stays busy while it renders the frames for Solve. It is free while the model runs.

### 6. Queue
- [ ] Runs one job at a time and records waiting, running, done or failed.
- [ ] With three jobs where one is broken, the other two finish.

### 7. Command line tool
- [ ] Two shot folders run from one command with Nuke closed.

### 8. Install and test on a real shot
Add to `~/.nuke/init.py`:

```python
nuke.pluginAddPath("<your path>/ST-MATTE_ANYTHING/nuke")
```

- [ ] One person, a correction mask, two or more people, a plate larger than HD.
- [ ] Cancel, reopen a saved script, check colour.

Needed for this step: a real shot, ideally with two people where one is briefly hidden.
