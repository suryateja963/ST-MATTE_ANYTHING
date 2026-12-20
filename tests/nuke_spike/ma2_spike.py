"""
Button code for the Step 2 spike. Answers four questions about Nuke Non-commercial:
does the node work in a big script, how many node lookups a button uses,
can it list the mask layers, and can it read a multichannel EXR made outside Nuke.
"""
import os

import nuke

LIMIT = 10  # node lookups per script run in Non-commercial


def lookups_left():
    """
    Use up what remains of the budget and count it. Call last.

    Each lookup must be a node not fetched before: Nuke does not charge
    again for a node Python is still holding.
    """
    left = 0
    for i in range(1, 26):
        try:
            if nuke.toNode("root.Filler%d" % i) is None:
                break
        except RuntimeError:
            break
        left += 1
    return left


def run(node):
    out = []
    try:
        work = node["work"].value()
        masks = node.input(0)                                    # lookup
        layers = sorted({c.split(".")[0] for c in masks.channels() if c.startswith("person_")})
        out.append("layers=%s" % ",".join(layers))
        with node:
            pick = nuke.toNode("Pick")                           # lookup
            write = nuke.toNode("WriteMask")                     # lookup
            read = nuke.toNode("ReadMatte")                      # lookup
        for layer in layers:                                     # one Write, any number of people
            for i in range(3):
                pick["expr%d" % i].setValue(layer + ".alpha")
            write["file"].setValue("%s/mask/%s.1001.png" % (work, layer))
            nuke.execute(write, 1001, 1001)
            out.append("wrote=%s" % os.path.isfile("%s/mask/%s.1001.png" % (work, layer)))
        read["file"].fromUserText(work + "/matte.1001.exr")
        read["reload"].execute()
        out.append("exr=%s" % ",".join(sorted(c for c in read.channels())))
        out.append("lookups_used=%d" % (LIMIT - lookups_left()))
    except Exception as e:
        out.append("ERROR %s: %s" % (type(e).__name__, e))
    line = " | ".join(out)
    print(">> " + line, flush=True)
    with open(node["work"].value() + "/result.txt", "a") as f:
        f.write(line + "\n")
