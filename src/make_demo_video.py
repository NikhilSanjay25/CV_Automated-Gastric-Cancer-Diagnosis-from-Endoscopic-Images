"""Render the synthetic 5-frame endoscopy clips as an animated GIF, with the
prediction of a single-frame ResNet-50 (sees only the current frame) next to
the proposed cascade (sees the whole clip), plus the Bi-LSTM attention weights.

Examples are selected from the Kvasir test set to illustrate each artifact
type (the aggregate numbers are in the paper's robustness table).

usage: python src/make_demo_video.py   ->  paper/figures/demo_clips.gif
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from common import (ARTIFACT_NAMES, CKPT, FIG, RES, abnormal_mask, corrupt, device, load_split,  # noqa: E402
                    make_windows, normalize, seed_all, to_input)
from models import TemporalBiLSTM, build, resnet_features  # noqa: E402

AMP = dict(device_type="mps", dtype=torch.float16)
S = 360                      # displayed frame size (px)
GREEN, RED, INK, MUTED, BG = (46, 125, 80), (200, 70, 50), (20, 30, 35), (95, 110, 120), (255, 255, 255)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONTB = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONTU = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"  # has the check / cross glyphs
f = lambda n, b=False: ImageFont.truetype(FONTB if b else FONT, n)


def load(name, tag, n_cls, dev):
    m, _ = build(name, n_cls, pretrained=False)
    m.load_state_dict(torch.load(os.path.join(CKPT, f"kvasir_{name}{tag}.pt"), map_location="cpu"))
    return m.to(dev).eval()


@torch.no_grad()
def run_clip(clip, single, gate, trunk, net, abn, tau):
    """clip: (1,k,3,H,W) in [0,1] -> single-frame probs, proposed probs, attention."""
    flat = normalize(clip[0])
    with torch.autocast(**AMP):
        ps = F.softmax(single(normalize(clip[:, -1])).float(), 1)[0].cpu().numpy()
        g = F.softmax(gate(flat).float(), 1).mean(0).cpu().numpy()           # temporally smoothed gate
        feat = trunk(flat).float()[None]
    y, att = net(feat, return_att=True)
    pt = F.softmax(y, 1)[0].cpu().numpy()
    if g[abn].sum() < tau:                                                    # bypass -> best normal class
        gn = g.copy(); gn[abn] = 0; pt = gn / gn.sum()
    return ps, pt, att[0].cpu().numpy()


def find_examples(x, y, te, classes, models, abn, tau, dev):
    """One clean clip + one clip per artifact type where the current frame is corrupted
    and the single-frame model is fooled while the proposed system is right."""
    want = ["polyps", "esophagitis", "ulcerative-colitis", "polyps", "dyed-lifted-polyps"]
    out = []
    for slot, kind in enumerate([None, 0, 2, 3]):
        target = classes.index(want[slot])
        for i in te[y[te] == target]:
            gen = torch.Generator().manual_seed(int(i))
            xb = to_input(torch.from_numpy(np.array(x[i:i + 1])), dev)  # copy: cache is a read-only memmap
            clip, _ = make_windows(xb, gen)
            if kind is not None:
                clip[0, -1] = corrupt(clip[0, -1:], gen, kind)[0]
            ps, pt, att = run_clip(clip, *models, abn, tau)
            ok_p = pt.argmax() == target
            ok_s = ps.argmax() == target
            if ok_p and (ok_s if kind is None else not ok_s):
                out.append(dict(clip=clip[0].cpu(), kind=kind, true=classes[target], ps=ps, pt=pt, att=att))
                break
    return out


def panel(ex, step, classes):
    """step 0..4: show frame `step`; step 5: final frame + verdicts."""
    W, H = S + 40, S + 250
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    title = "Clean clip" if ex["kind"] is None else f"{ARTIFACT_NAMES[ex['kind']]} on current frame"
    d.text((20, 10), title, font=f(18, True), fill=INK)
    d.text((20, 34), f"True class: {ex['true']}", font=f(15), fill=MUTED)
    t = min(step, 4)
    fr = (ex["clip"][t].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    im.paste(Image.fromarray(fr).resize((S, S), Image.BICUBIC), (20, 60))
    label = f"frame t-{4 - t}" if t < 4 else "frame t (current)"
    d.rounded_rectangle((26, 66, 26 + 8 + d.textlength(label, font=f(14, True)), 88), 5, fill=(0, 0, 0))
    d.text((30, 68), label, font=f(14, True), fill=(255, 255, 255))
    # timeline with attention weights as bar heights
    y0 = 60 + S + 12
    for k in range(5):
        x0 = 20 + k * (S // 5)
        on = k <= t
        a = ex["att"][k] if step >= 5 else 0
        d.rectangle((x0 + 4, y0, x0 + S // 5 - 4, y0 + 8), fill=(42, 127, 142) if on else (220, 226, 228))
        if step >= 5:
            h = int(40 * a / max(ex["att"].max(), 1e-6))
            d.rectangle((x0 + 18, y0 + 76 - h, x0 + S // 5 - 18, y0 + 76), fill=(42, 127, 142))
            d.text((x0 + 18, y0 + 78), f"{a:.2f}", font=f(12), fill=MUTED)
    if step >= 5:
        d.text((20, y0 + 14), "Bi-LSTM attention per frame", font=f(12), fill=MUTED)
        for row, (who, p) in enumerate((("ResNet-50, frame t only", ex["ps"]), ("Proposed, all 5 frames", ex["pt"]))):
            pred = classes[p.argmax()]; ok = pred == ex["true"]
            yy = y0 + 100 + row * 34
            d.rounded_rectangle((20, yy, W - 20, yy + 28), 6, fill=GREEN if ok else RED)
            d.text((28, yy + 3), "✓" if ok else "✗", font=ImageFont.truetype(FONTU, 17), fill=(255, 255, 255))
            d.text((48, yy + 6), f"{who}: {pred} ({p.max() * 100:.0f}%)", font=f(13, True), fill=(255, 255, 255))
    return im


def main():
    seed_all(0); dev = device()
    x, y, split, classes, _ = load_split("kvasir")
    te = np.where(split == "test")[0]
    n = len(classes); abn = abnormal_mask("kvasir", classes)
    tau = json.load(open(os.path.join(RES, "kvasir_proposed.json")))["tau"]
    single = load("resnet50", "", n, dev)
    gate = load("mobilenetv2", "_focal", n, dev)
    res = load("resnet50", "_focal", n, dev); trunk = resnet_features(res).eval()
    net = TemporalBiLSTM(2048, 256, n).to(dev)
    net.load_state_dict(torch.load(os.path.join(CKPT, "kvasir_bilstm.pt"), map_location="cpu")); net.eval()
    exs = find_examples(x, y, te, classes, (single, gate, trunk, net), abn, tau, dev)
    print("examples:", [(e["true"], e["kind"]) for e in exs])
    frames, durations = [], []
    for step in range(6):
        ps = [panel(e, step, classes) for e in exs]
        w, h = ps[0].size
        grid = Image.new("RGB", (w * 2, h * 2 + 56), BG)
        for k, p in enumerate(ps):
            grid.paste(p, ((k % 2) * w, (k // 2) * h))
        ImageDraw.Draw(grid).multiline_text((20, h * 2 + 6), "Synthetic 5-frame clips built from Kvasir test images (illustrative examples).\n"
                                            "The single-frame model sees only frame t; the proposed system sees all 5 frames.",
                                            font=f(13), fill=MUTED, spacing=4)
        frames.append(grid); durations.append(600 if step < 5 else 3500)
    out = os.path.join(FIG, "demo_clips.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    frames[-1].save(os.path.join(FIG, "demo_clips_final.png"))
    print("wrote", out)


if __name__ == "__main__":
    main()
