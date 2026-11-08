"""Check --head-type before the decoder runs.  Downloads nothing new; no training.

  1. linear is unchanged: with the same seed, the working-tree DINOv2Seg with
     head_type="linear" has exactly the parameters (names, shapes, values) of
     the committed (HEAD) DINOv2Seg, and gives bit-identical logits.
  2. Old runs still rebuild: build_model on the recorded args of an existing
     run (no head_type key) gives a linear head, and its last.pt loads with no
     missing trainable and no unexpected keys.
  3. Parameter counts of mlp and mlp_ctx for 7 (LoveDA) and 16 (iSAID) classes.
  4. mlp_ctx with all conv weights and biases zero equals mlp with the same
     fc1/fc2 -- the residual path is exact.
  5. The depthwise conv mixes the right neighbours: with a kernel that copies
     the token to the right, on a non-square 3x5 grid, every output matches a
     hand computation over the row-major token index.

    uv run python scripts/check_heads.py
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from lora_dino.model import DINOv2Seg, MLPHead
from lora_dino.train_v2 import build_model


def head_model_module():
    """Import the committed model.py (and data.py, which it imports) from git HEAD."""
    repo = Path(__file__).resolve().parents[1]
    pkg = Path(tempfile.mkdtemp()) / "lora_dino_head"
    pkg.mkdir()
    for f in ("__init__.py", "data.py", "model.py"):
        (pkg / f).write_bytes(subprocess.check_output(
            ["git", "show", f"HEAD:src/lora_dino/{f}"], cwd=repo))
    sys.path.insert(0, str(pkg.parent))
    import lora_dino_head.model as mod
    sys.path.pop(0)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/p2_isaid_r8_s0",
                    help="an existing run whose last.pt must still load")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fails = []

    # --- 1. linear unchanged ---------------------------------------------------
    H = head_model_module()
    torch.manual_seed(0)
    old = H.DINOv2Seg(num_classes=16).to(dev).eval()
    torch.manual_seed(0)
    new = DINOv2Seg(num_classes=16, head_type="linear").to(dev).eval()
    so, sn = old.state_dict(), new.state_dict()
    same_params = so.keys() == sn.keys() and all(torch.equal(so[k], sn[k]) for k in so)
    x = torch.randn(2, 3, 518, 518, device=dev)
    with torch.no_grad():
        yo, yn = old(x), new(x)
    same_out = torch.equal(yo, yn)
    print(f"[1] linear head vs HEAD: identical parameters {'YES' if same_params else 'NO'}, "
          f"identical logits {'YES' if same_out else 'NO'} "
          f"(max difference {(yo - yn).abs().max().item():.1e})")
    if not (same_params and same_out):
        fails.append(1)
    del old, new

    # --- 2. an existing run still rebuilds -----------------------------------------
    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    assert "head_type" not in cfg, "pick a run recorded before --head-type existed"
    n_cls = 16 if cfg["dataset"] == "isaid" else 7
    m = build_model(argparse.Namespace(**cfg), n_cls)
    ck = torch.load(run / "last.pt", weights_only=True)
    missing, unexpected = m.load_state_dict(ck["state"], strict=False)
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    ok = m.head_type == "linear" and not unexpected and not lost
    print(f"[2] {run.name}: rebuilt with head '{m.head_type}', last.pt loads -- unexpected "
          f"{len(unexpected)}, trainable missing {len(lost)}: {'YES' if ok else 'NO'}")
    if not ok:
        fails.append(2)
    del m

    # --- 3. parameter counts ---------------------------------------------------------
    for c in (7, 16):
        n = {k: sum(p.numel() for p in MLPHead(768, c, 256, ctx).parameters())
             for k, ctx in (("mlp", 0), ("mlp_ctx", 2))}
        print(f"[3] {c} classes: linear {768 * c + c:,}, mlp {n['mlp']:,}, "
              f"mlp_ctx {n['mlp_ctx']:,} (+{100 * (n['mlp_ctx'] / n['mlp'] - 1):.1f}%)")

    # --- 4. zero convs: mlp_ctx == mlp ---------------------------------------------
    torch.manual_seed(1)
    a = MLPHead(768, 16, 256, 0)
    b = MLPHead(768, 16, 256, 2)
    b.fc1.load_state_dict(a.fc1.state_dict())
    b.fc2.load_state_dict(a.fc2.state_dict())
    for conv in b.ctx:
        torch.nn.init.zeros_(conv.weight)
        torch.nn.init.zeros_(conv.bias)
    t = torch.randn(2, 37 * 19, 768)
    with torch.no_grad():
        d = (a(t, 37, 19) - b(t, 37, 19)).abs().max().item()
    print(f"[4] mlp_ctx with zero convs vs mlp: max difference {d:.1e} -- "
          f"{'same' if d == 0 else 'DIFFERENT'}")
    if d != 0:
        fails.append(4)

    # --- 5. spatial orientation --------------------------------------------------------
    h, w, k = 3, 5, 4
    m5 = MLPHead(k, k, k, 2)
    with torch.no_grad():
        for lin in (m5.fc1, m5.fc2):              # identity layers
            lin.weight.copy_(torch.eye(k))
            lin.bias.zero_()
        for conv in m5.ctx:
            conv.weight.zero_()
            conv.bias.zero_()
        m5.ctx[0].weight[:, 0, 1, 2] = 1.0        # out(i, j) = in(i, j+1), zero past the edge
        t = torch.randn(1, h * w, k)
        got = m5(t, h, w)[0]
    z = F.gelu(t[0])                              # after fc1 + GELU
    want = torch.empty_like(z)
    for i in range(h):
        for j in range(w):
            right = z[i * w + j + 1] if j + 1 < w else torch.zeros(k)
            want[i * w + j] = z[i * w + j] + F.gelu(right)
    d = (got - want).abs().max().item()
    print(f"[5] right-neighbour kernel on a {h}x{w} grid vs hand computation: "
          f"max difference {d:.1e} -- {'same' if d < 1e-6 else 'DIFFERENT'}")
    if d >= 1e-6:
        fails.append(5)

    if fails:
        raise SystemExit(f"CHECK FAILED: {fails}")
    print("\nall checks passed")


if __name__ == "__main__":
    main()