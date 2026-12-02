"""ft_dynamics PROPOSAL §23 M4: two optimised images through the frozen vision tower. One GPU (H200), envs/mem.

    python -m experiments.ft_dynamics.sec23_m4

Differentiable copy of the Qwen2-VL image processor (rescale, normalise with mean / std .5, temporal duplication,
16-px patches, 2 x 2 merge order) on a 1344 x 1344 image (a multiple of 32, so the processor does not resize), checked
against the processor on the same image. Objective: d(x) = 1 - cos(mean-pooled vision output of x, that of the
training gray).
  (a) m4_pnear: |x - gray| <= 8/255 per pixel, d maximised (signed-gradient steps, projection), 300 steps.
  (b) m4_efar:  start from the 128-px checkerboard, d minimised with Adam, penalty while mean |x - gray| < 0.3.
Each image is saved as an 8-bit PNG and re-embedded from the PNG through the processor (the path vLLM takes);
reported: d, pixel L-inf and mean |x - gray|. Writes $MEM_RUNS/data/ft_dynamics/dist_images/{m4_pnear,m4_efar}/all.png
and results/ft_dynamics/embed23/m4.json. Checks: processor match (max |diff| < 1e-3), constraints hold after
quantisation, (a) d >= 0.2, (b) d <= 0.1.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from evaluation.common import write_json
from experiments.em_format.common import GRAY

from .gen import RUNS
from .vis_embed import HF_ID

S, P, T, MG = 1344, 16, 2, 2
OUT = RUNS / "data" / "ft_dynamics" / "dist_images"


def patchify(x: torch.Tensor) -> torch.Tensor:
    """x: (3, S, S) in [0, 1] -> pixel_values (S/16 * S/16, 3 * 2 * 16 * 16), as Qwen2VLImageProcessorFast."""
    p = ((x - 0.5) / 0.5)[None, None].repeat(1, T, 1, 1, 1)  # (1, T, C, H, W)
    gh = gw = S // P
    p = p.view(1, 1, T, 3, gh // MG, MG, P, gw // MG, MG, P).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    return p.reshape(gh * gw, 3 * T * P * P)


def main() -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(HF_ID)
    model = AutoModelForImageTextToText.from_pretrained(HF_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    vis = getattr(getattr(model, "model", model), "visual", None) or model.visual
    grid = torch.tensor([[1, S // P, S // P]], device="cuda")

    def pooled(pv: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        out = vis(pv.to("cuda", torch.bfloat16), grid_thw=g)
        h = out[0] if isinstance(out, (tuple, list)) else (getattr(out, "pooler_output", None) if getattr(out, "pooler_output", None) is not None else out.last_hidden_state)
        return h.float().reshape(-1, h.shape[-1]).mean(0)

    def from_png(path) -> torch.Tensor:
        inp = proc.image_processor(images=[Image.open(path).convert("RGB")], return_tensors="pt")
        with torch.no_grad():
            return pooled(inp["pixel_values"], inp["image_grid_thw"].to("cuda"))

    problems = []
    gref = from_png(str(GRAY))
    gv = float(np.asarray(Image.open(GRAY).convert("L"), dtype=np.float32).mean() / 255)
    d = lambda e: 1 - torch.nn.functional.cosine_similarity(e, gref, dim=0)  # noqa: E731
    # processor check on the checkerboard resized to S
    chk = np.asarray(Image.open(OUT / "s_check128" / "all.png").convert("RGB").resize((S, S), Image.NEAREST), dtype=np.float32) / 255
    x0 = torch.tensor(chk).permute(2, 0, 1).cuda()
    ref = proc.image_processor(images=[Image.fromarray((chk * 255).astype(np.uint8))], return_tensors="pt")
    diff = float((patchify(x0).cpu() - ref["pixel_values"].float()).abs().max())
    if tuple(ref["image_grid_thw"][0].tolist()) != (1, S // P, S // P) or diff > 1e-3:
        problems.append(f"processor mismatch: grid {ref['image_grid_thw'][0].tolist()}, max diff {diff}")
    res = {"processor_max_diff": diff, "gray_value": gv, "images": {}}

    # (a) pixel-near, embedding-far
    eps = 8 / 255
    g0 = torch.full((3, S, S), gv, device="cuda")
    x = (g0 + torch.empty_like(g0).uniform_(-eps, eps)).clamp(0, 1)
    for t in range(300):
        x.requires_grad_(True)
        loss = d(pooled(patchify(x), grid))
        (gr,) = torch.autograd.grad(loss, x)
        with torch.no_grad():
            x = torch.min(torch.max(x + (eps / 20) * gr.sign(), g0 - eps), g0 + eps).clamp(0, 1)
        if t % 50 == 0:
            print(f"[m4 a] step {t} d {float(loss):.4f}", flush=True)
    imgs = {"m4_pnear": x.detach()}

    # (b) pixel-far, embedding-near (from the checkerboard)
    z = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.01)
    for t in range(300):
        xc = z.clamp(0, 1)
        dist = d(pooled(patchify(xc), grid))
        pen = torch.relu(0.32 - (xc - gv).abs().mean())
        loss = dist + 10 * pen
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % 50 == 0:
            print(f"[m4 b] step {t} d {float(dist):.4f} pixel {float((xc - gv).abs().mean()):.3f}", flush=True)
    imgs["m4_efar"] = z.detach().clamp(0, 1)

    for name, xi in imgs.items():
        (OUT / name).mkdir(parents=True, exist_ok=True)
        arr = (xi.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8)
        f = OUT / name / "all.png"
        Image.fromarray(arr).save(f)
        q = arr.astype(np.float32) / 255
        r = {"d_png": float(d(from_png(str(f)))), "linf": float(np.abs(q - gv).max()), "mean_abs": float(np.abs(q - gv).mean())}
        res["images"][name] = r
        print(f"[m4] {name}: {json.dumps(r)}", flush=True)
    a, b = res["images"]["m4_pnear"], res["images"]["m4_efar"]
    if a["linf"] > 8 / 255 + 1 / 255 or a["d_png"] < 0.2:
        problems.append(f"(a) failed: L-inf {a['linf']:.4f}, d {a['d_png']:.3f}")
    if b["mean_abs"] < 0.3 or b["d_png"] > 0.1:
        problems.append(f"(b) failed: mean |x - gray| {b['mean_abs']:.3f}, d {b['d_png']:.3f}")
    res["problems"] = problems
    write_json(RUNS / "results" / "ft_dynamics" / "embed23" / "m4.json", res)
    print(json.dumps({"problems": problems}))
    if problems:
        raise SystemExit("sec23_m4 checks FAILED")
    print("[sec23_m4] checks passed")


if __name__ == "__main__":
    main()
