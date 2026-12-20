"""
Makes the ONNX models for the "onnx" backend from the PyTorch model.

  venv/Scripts/python.exe worker/ma2_export_onnx.py [folder]      (default: worker/onnx_models)

Needs the packages in requirements-onnx.txt. Takes a minute or two. The models are about 215 MB and are
not part of the repository.
"""
import os
import subprocess
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCKS = ("enc_image", "enc_mask", "enc_mask_deep", "read", "read_first", "segment")


def example(net, name):
    """Inputs of the right shapes for tracing. Only the shapes matter; the sizes can change afterwards."""
    import torch
    h, w = 22, 40  # a 352x640 image at 1/16
    H, W = 16 * h, 16 * w
    c = net.pixel_dim
    r = lambda *shape: torch.rand(*shape, device="cuda") if torch.cuda.is_available() else torch.rand(*shape)
    ms = [r(1, d, H // s, W // s) for d, s in zip(net.ms_dims, (16, 8, 4, 2, 1))]
    N = 4 * h * w
    obj = r(1, 16, net.embed_dim + 1)
    if name == "enc_image":
        return [r(1, 3, H, W)]
    if name.startswith("enc_mask"):
        return [r(1, 3, H, W), r(1, c, h, w), r(1, 1, net.sensory_dim, h, w), (r(1, 1, H, W) > 0.5).float()]
    if name == "read":
        return [r(1, c, h, w), r(1, net.key_dim, h, w), r(1, net.key_dim, h, w), r(1, 1, H, W),
                r(1, net.key_dim, N), r(1, 1, N), r(1, net.value_dim, N), r(1, net.sensory_dim, h, w), obj,
                r(1, c, h, w), r(1, 1, net.value_dim, h, w), r(1, 1, H, W)]
    if name == "read_first":
        return [r(1, c, h, w), r(1, 1, net.value_dim, h, w), r(1, 1, H, W), r(1, net.sensory_dim, h, w), obj]
    return ms + [r(1, 1, net.value_dim, h, w), r(1, 1, net.sensory_dim, h, w)]  # segment


def dynamic_dims(name, args):
    """Every dimension that depends on the image or the memory size can change."""
    auto = __import__("torch").export.Dim.AUTO
    spatial = {  # argument index -> (height axis, width axis), or the memory axis
        "enc_image": {0: (2, 3)},
        "enc_mask": {0: (2, 3), 1: (2, 3), 2: (3, 4), 3: (2, 3)},
        "read": {0: (2, 3), 1: (2, 3), 2: (2, 3), 3: (2, 3), 4: (2,), 5: (2,), 6: (2,), 7: (2, 3), 9: (2, 3),
                 10: (3, 4), 11: (2, 3)},
        "read_first": {0: (2, 3), 1: (3, 4), 2: (2, 3), 3: (2, 3)},
        "segment": {0: (2, 3), 1: (2, 3), 2: (2, 3), 3: (2, 3), 4: (2, 3), 5: (3, 4), 6: (3, 4)},
    }
    table = spatial["enc_mask" if name.startswith("enc_mask") else name]
    return tuple({axis: auto for axis in table[i]} if i in table else None for i in range(len(args)))


def export_block(name, folder):
    import torch
    sys.path.insert(0, HERE)
    import ma2_onnx_blocks as b
    from matanyone2.utils.get_default_model import get_matanyone2_model
    ckpt = os.path.join(HERE, "pretrained_models", "matanyone2.pth")
    net = get_matanyone2_model(ckpt, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    module = {"enc_image": lambda: b.EncImg(net), "enc_mask": lambda: b.EncMask(net, False),
              "enc_mask_deep": lambda: b.EncMask(net, True), "read": lambda: b.Read(net),
              "read_first": lambda: b.ReadFirst(net), "segment": lambda: b.Seg(net, True)}[name]()
    args = example(net, name)
    with torch.no_grad():
        program = torch.export.export(module, tuple(args), dynamic_shapes=dynamic_dims(name, args), strict=False)
        torch.onnx.export(program, tuple(args), dynamo=True, opset_version=18).save(os.path.join(folder, name + ".onnx"))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--block":  # one block, in its own process
        warnings.filterwarnings("ignore")
        return export_block(sys.argv[2], os.environ["MA2_ONNX_OUT"])
    folder = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "onnx_models"))
    os.makedirs(folder, exist_ok=True)
    env = dict(os.environ, MA2_ONNX_OUT=folder, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for name in BLOCKS:  # one process each: tracing one block must not touch the next
        print("exporting %s ..." % name, flush=True)
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--block", name], env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0 or not os.path.isfile(os.path.join(folder, name + ".onnx")):
            print(r.stdout[-1500:] + r.stderr[-2500:])
            print("Failed on %s. Did you install requirements-onnx.txt?" % name)
            return 1
    print("Done: %s" % folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
