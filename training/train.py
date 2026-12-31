"""Train the conditional motion prior and export an ONNX generator.

Usage:  python train.py --dataset motion_dataset.npz --out runs/motion-flow
Smoke:  python train.py --dataset motion_dataset.npz --max-windows 128 --epochs 2 --device cpu
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from motion_flow import (
    COND_DIM, FRAME_DIM, STYLE_NAMES, KEYFRAMES, ExportWrapper, build_model, flow_loss,
)

ROOT = Path(__file__).resolve().parents[1]


# Left and right joints of the 22-joint rig.
SWAP = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20]


def mirrored(x: torch.Tensor) -> torch.Tensor:
    """The same phrase danced on the other side. Doubles the data without inventing movement."""
    six = x[..., :132].reshape(*x.shape[:-1], 22, 6)[..., SWAP, :].clone()
    six[..., [1, 2, 3]] *= -1
    root = x[..., 132:].clone()
    root[..., 0] *= -1
    return torch.cat((six.reshape(*x.shape[:-1], 132), root), dim=-1)


def motion_speed(x: torch.Tensor) -> torch.Tensor:
    """Mean keyframe-to-keyframe joint rotation angle (rad), pose dims only."""
    q = x[:, :, :132].reshape(x.shape[0], KEYFRAMES, 22, 6)
    a = q[..., :3]
    b = q[..., 3:6]
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    b = b - (a * b).sum(-1, keepdim=True) * a
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c = torch.cross(a, b, dim=-1)
    m = torch.stack((a, b, c), dim=-1)  # [B,T,J,3,3] columns
    rel = m[:, 1:].transpose(-1, -2) @ m[:, :-1]
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(((trace - 1) / 2).clamp(-1, 1))
    return angle.mean(dim=(1, 2))


@torch.no_grad()
def evaluate(model, x_val, cond_val, steps, samples=64):
    model.eval()
    # Seed validation noise without disturbing the training RNG stream.
    devices = [x_val.device] if x_val.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(1234)
        losses = []
        loader = DataLoader(TensorDataset(x_val, cond_val), batch_size=128)
        for xb, cb in loader:
            losses.append(float(flow_loss(model, xb, cb)))
        val_loss = float(np.mean(losses))
        if len(x_val) == 0:
            return {"val_loss": val_loss}
        cond = cond_val[:samples]
        noise = torch.randn((len(cond), KEYFRAMES, FRAME_DIM), device=x_val.device)
        made = model.sample(noise, cond, steps)
    real_speed = motion_speed(x_val[:len(cond)])
    made_speed = motion_speed(made)
    energy = cond[:, len(STYLE_NAMES)]
    corr = 0.0
    if len(cond) > 2 and made_speed.std() > 1e-6 and energy.std() > 1e-6:
        corr = float(torch.corrcoef(torch.stack((made_speed, energy)))[0, 1])
    metrics = {
        "val_loss": round(val_loss, 5),
        "real_speed": round(float(real_speed.mean()), 4),
        "made_speed": round(float(made_speed.mean()), 4),
        "speed_ratio": round(float(made_speed.mean() / real_speed.mean().clamp_min(1e-6)), 3),
        "energy_speed_corr": round(corr, 3),
    }
    return metrics


def export_onnx(model, path: Path, steps: int, device: torch.device) -> dict:
    wrapper = ExportWrapper(model, steps).to(device).eval()
    noise = torch.randn(2, KEYFRAMES, FRAME_DIM, device=device)
    cond = torch.zeros(2, COND_DIM, device=device)
    cond[:, 0] = 1.0
    kwargs = dict(input_names=["noise", "cond"], output_names=["motion"],
                  dynamic_axes={"noise": {0: "batch"}, "cond": {0: "batch"}, "motion": {0: "batch"}},
                  opset_version=17)
    try:
        torch.onnx.export(wrapper, (noise, cond), str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (noise, cond), str(path), **kwargs)
    result = {"path": str(path), "bytes": path.stat().st_size, "verified": False}
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        expect = wrapper(noise, cond).detach().cpu().numpy()
        got = session.run(None, {"noise": noise.cpu().numpy(), "cond": cond.cpu().numpy()})[0]
        result["verified"] = bool(np.allclose(expect, got, atol=2e-4, rtol=2e-3))
        result["maxDiff"] = float(np.max(np.abs(expect - got)))
    except Exception as exc:  # verification must not hide a saved model
        result["verifyError"] = str(exc)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "training" / "motion_dataset.npz"))
    parser.add_argument("--out", default=str(ROOT / "training" / "runs" / "motion-flow"))
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-mirror", action="store_true", help="Train without left-right mirrored phrases.")
    parser.add_argument("--ema", type=float, default=0.995, help="Weight averaging. 0 turns it off.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false.")

    data = np.load(args.dataset)
    x = torch.from_numpy(np.asarray(data["x"], dtype=np.float32))
    cond = torch.from_numpy(np.asarray(data["cond"], dtype=np.float32))
    is_val = np.asarray(data["is_val"], dtype=bool)
    if args.max_windows:
        take = np.flatnonzero(~is_val)[:args.max_windows]
        val_take = np.flatnonzero(is_val)[:max(16, args.max_windows // 4)]
        if len(val_take) == 0:
            val_take = take[:16]
        train_idx, val_idx = take, val_take
    else:
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    if len(train_idx) < 8:
        raise SystemExit(f"Need at least 8 training windows, found {len(train_idx)}.")
    if len(val_idx) == 0:
        val_idx = train_idx[-max(1, len(train_idx) // 10):]
    print(f"device={device} train={len(train_idx)} val={len(val_idx)} dims={tuple(x.shape)}")

    x_train, cond_train = x[train_idx].to(device), cond[train_idx].to(device)
    x_val, cond_val = x[val_idx].to(device), cond[val_idx].to(device)
    both = x_train if args.no_mirror else torch.cat((x_train, mirrored(x_train)))
    mean = both.mean(dim=(0, 1))
    std = both.std(dim=(0, 1)).clamp_min(1e-3)
    model = build_model({"hidden": args.hidden}).to(device)
    model.set_stats(mean.cpu(), std.cpu())
    averaged = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr / 50)
    # Rare styles come up more often than their share, common ones less.
    style = cond_train[:, :-2].argmax(dim=1).cpu()
    weights = torch.bincount(style).clamp_min(1).float().pow(-.6)[style]
    loader = DataLoader(TensorDataset(x_train, cond_train), batch_size=args.batch,
                        sampler=WeightedRandomSampler(weights, len(weights)),
                        drop_last=len(train_idx) > args.batch)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_loss, best_state, history = float("inf"), None, []
    started = time.time()
    first = 1
    if (out / "resume.pt").exists():
        saved = torch.load(out / "resume.pt", weights_only=False)
        for part, name in ((model, "model"), (averaged, "averaged"), (optimizer, "optimizer"), (scheduler, "scheduler")):
            part.load_state_dict(saved[name])
        (best_loss, best_state), history, first = saved["best"], saved["history"], saved["epoch"] + 1
        print(f"continuing from epoch {first}")
    for epoch in range(first, args.epochs + 1):
        model.train()
        running = 0.0
        for xb, cb in loader:
            if not args.no_mirror:
                flip = torch.rand(len(xb), device=device) < .5
                xb = torch.where(flip[:, None, None], mirrored(xb), xb)
            optimizer.zero_grad(set_to_none=True)
            loss = flow_loss(model, xb, cb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for slow, now in zip(averaged.parameters(), model.parameters()):
                    slow.lerp_(now, 1 - args.ema)
            running += float(loss.detach()) * len(xb)
        scheduler.step()
        if epoch % 5 and epoch != args.epochs:
            continue
        metrics = evaluate(averaged, x_val, cond_val, args.steps)
        train_loss = running / len(train_idx)
        metrics.update(epoch=epoch, train_loss=round(train_loss, 5),
                       lr=round(optimizer.param_groups[0]["lr"], 6))
        history.append(metrics)
        if metrics["val_loss"] < best_loss:
            best_loss = metrics["val_loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in averaged.state_dict().items()}
        print(f"epoch {epoch:3d}/{args.epochs} train={train_loss:.5f} "
              f"val={metrics['val_loss']:.5f} speed_ratio={metrics.get('speed_ratio')} "
              f"corr={metrics.get('energy_speed_corr')} ({time.time()-started:.1f}s)", flush=True)
        torch.save({"epoch": epoch, "model": model.state_dict(), "averaged": averaged.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "best": (best_loss, best_state), "history": history}, out / "resume.pt")

    model.load_state_dict(best_state)
    config = {"hidden": args.hidden, "dilations": [1, 2, 4, 8, 1, 2],
              "steps": args.steps, "style_names": list(STYLE_NAMES), "keyframes": KEYFRAMES,
              "cond_dim": COND_DIM, "frame_dim": FRAME_DIM}
    torch.save({"config": config, "state_dict": best_state, "style_names": list(STYLE_NAMES)}, out / "checkpoint.pt")
    final_metrics = evaluate(model, x_val, cond_val, args.steps)
    onnx_info = export_onnx(model, out / "motion_flow.onnx", args.steps, device)
    report = {
        "config": {**config, "batch": args.batch, "lr": args.lr, "epochs": args.epochs,
                   "mirror": not args.no_mirror, "ema": args.ema,
                   "trainWindows": int(len(train_idx)), "valWindows": int(len(val_idx)),
                   "device": str(device), "seconds": round(time.time() - started, 1)},
        "bestEpoch": min(history, key=lambda m: m["val_loss"])["epoch"],
        "final": final_metrics, "onnx": onnx_info, "history": history,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("config", "bestEpoch", "final", "onnx")}, indent=2))


if __name__ == "__main__":
    main()
