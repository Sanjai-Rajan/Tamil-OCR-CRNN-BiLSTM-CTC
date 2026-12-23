"""Fine-tune a trained checkpoint (default: Experiment 002-A) and accept the result only if validation improves.

    python -B tools/finetune.py --check                     # verify files and GPU, about 1 minute, trains nothing
    python -B tools/finetune.py --out runs/finetune_003     # the run

It reuses the project's own training parts (src/train.py, src/data/datasets.py) without changing them. The starting
checkpoint is only read. Everything is written to --out, which must not exist yet. The test split is never opened.

What differs from the two short fine-tunes of 2026-10-17 (one epoch at 1e-4, both worse than 002-A):
  * lower learning rate (3e-5 instead of 1e-4);
  * batch-norm statistics stay at their 002-A values (--bn train restores the old behaviour);
  * an exponential moving average (EMA) of the weights is evaluated next to the raw weights;
  * training labels that are impossible Tamil spellings (legacy font encoding) are left out, not corrected;
  * the starting model is scored first, in the same way, and validation runs several times during training.

Selection rule, fixed before any run: a candidate is saved as best.pth only if its handwriting validation CER is lower
than the starting model's AND its synthetic-print WER is at most --print-tolerance points higher. If no candidate
passes, no best.pth is written and the result is NOT IMPROVED. Because several candidates are compared on the same
validation set, a small gain is optimistic; the report gives a paired exact test of changed words next to it.
"""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import charset as cs  # noqa: E402
from src.data.datasets import ManifestDataset, MixtureDataset  # noqa: E402
from src.metrics import Scoreboard  # noqa: E402
from src.train import (TrainStep, build_model, build_optim, build_source, make_loader, make_sampler,  # noqa: E402
                       seed_everything)

SHA_002A = "fb29131ed71fe0c89229497d0171b1ff2de4e1e581b4d8c1e09d6fbbaf62d5f1"
SIGNS = set("\u0bbe\u0bbf\u0bc0\u0bc1\u0bc2\u0bc6\u0bc7\u0bc8\u0bca\u0bcb\u0bcc\u0bcd\u0bd7")   # vowel signs, pulli


def possible_tamil(label):
    """False if a vowel sign or pulli does not directly follow a consonant (e.g. the legacy-encoding error மாதிாி)."""
    return all(c not in SIGNS or (i > 0 and "\u0b95" <= label[i - 1] <= "\u0bb9") for i, c in enumerate(label))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mcnemar(fixed, broken):
    """Two-sided exact p-value for `fixed` vs `broken` words under equal chances."""
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    top = max(logs)
    return min(1.0, 2 * math.exp(top) * sum(math.exp(x - top) for x in logs))


class Ema:
    """Moving average of the weights. Batch-norm statistics are copied from the live model, not averaged."""

    def __init__(self, model, decay):
        self.model, self.decay, self.n = copy.deepcopy(model).eval(), decay, 0
        self.model.rnn.flatten_parameters()

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(list(self.model.parameters()), list(model.parameters()), 1 - d)
        for a, b in zip(self.model.buffers(), model.buffers()):
            a.copy_(b)


def train_mode(model, bn):
    model.train()
    if bn == "frozen":
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()


@torch.no_grad()
def score(model, loader, device, amp):
    """Metrics plus one correct/wrong flag per word (always in the same order), greedy decoding as in src.train."""
    model.eval()
    board, right = Scoreboard(), []
    for batch in loader:
        if batch is None:
            continue
        with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
            logits, lengths = model(batch["images"].to(device, non_blocking=True), batch["widths"])
        best = logits.float().argmax(-1).cpu()
        for i, ref in enumerate(batch["texts"]):
            hyp = cs.decode(cs.ctc_greedy_collapse(best[: lengths[i], i].tolist()))
            board.add(ref, hyp, batch["sources"][i])
            right.append(ref == hyp)
    a = board.summary()["all"]
    return {"n": a["n"], "cer_pct": 100 * a["cer"], "wer_pct": 100 * a["wer"]}, right


def accepted(cand, base, tolerance):
    return cand["handwriting"]["cer_pct"] < base["handwriting"]["cer_pct"] and \
        cand["print"]["wer_pct"] <= base["print"]["wer_pct"] + tolerance


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/experiment_002a.yaml", help="data, model and batch settings")
    ap.add_argument("--init", default="runs/experiment_002a/best.pth", help="starting checkpoint (read only)")
    ap.add_argument("--init-sha256", default=SHA_002A, help="expected hash of --init; 'any' skips the check")
    ap.add_argument("--out", default="runs/finetune_003")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epoch-size", type=int, default=151472, help="training words in the run (one pass)")
    ap.add_argument("--evals", type=int, default=6, help="validations during the run")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--bn", choices=("frozen", "train"), default="frozen")
    ap.add_argument("--print-tolerance", type=float, default=0.1, help="allowed print WER increase, points")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=142)
    ap.add_argument("--check", action="store_true", help="verify everything and run 3 steps; write nothing")
    ap.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))
    tc, mc = dict(cfg["train"], lr=a.lr, epochs=1), cfg["model"]
    if a.workers is not None:
        tc["num_workers"] = a.workers
    out = ROOT / a.out
    if out.exists() and not a.check:
        sys.exit(f"STOP: {a.out} already exists. Choose another --out; nothing is ever overwritten.")
    needed = [a.init] + [s.get("path") or s.get("vocab") for s in cfg["sources"]] + [v["path"] for v in cfg["val"]]
    missing = [p for p in dict.fromkeys(needed) if p and not (ROOT / p).is_file()]
    if missing:
        sys.exit("STOP: missing files under " + str(ROOT) + ":\n  " + "\n  ".join(missing))
    digest = sha256(ROOT / a.init)
    if a.init_sha256 != "any" and digest != a.init_sha256:
        sys.exit(f"STOP: {a.init} has SHA-256 {digest}, expected {a.init_sha256}.")
    if not torch.cuda.is_available() and not a.allow_cpu:
        sys.exit("STOP: PyTorch does not see the NVIDIA GPU. Use the project's .venv, or --allow-cpu for a tiny test.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    seed_everything(a.seed)

    log_f = None

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if log_f:
            log_f.write(line + "\n"); log_f.flush()

    if not a.check:
        out.mkdir(parents=True)
        log_f = open(out / "train.log", "w", encoding="utf-8")
    log(f"start {a.init} ({digest[:12]}...)  device={torch.cuda.get_device_name() if amp else 'cpu'}  lr={a.lr}  "
        f"ema={a.ema}  bn={a.bn}  seed={a.seed}")

    # data: the configuration's own sources, minus impossible handwriting labels
    sources, excluded = [], []
    for i, spec in enumerate(cfg["sources"]):
        s = build_source(spec, a.seed + i)
        if isinstance(s, ManifestDataset):
            excluded += [(Path(p).name, t) for p, t in s.items if not possible_tamil(t)]
            s.items = [(p, t) for p, t in s.items if possible_tamil(t)]
        sources.append(s)
        log(f"source {spec['name']}: {len(s):,}")
    log(f"left out {len(excluded)} training images with an impossible Tamil spelling")
    train_ds = MixtureDataset(sources, [float(s.get("weight", 1)) for s in cfg["sources"]], a.epoch_size, seed=a.seed)
    sampler = make_sampler(train_ds, tc, train=True, seed=a.seed)
    total = len(sampler.batches(0))
    vals = {"handwriting": ManifestDataset(ROOT / cfg["val"][0]["path"], "handwriting"),
            "print": ManifestDataset(ROOT / cfg["val"][1]["path"], "print")}
    val_samplers = {k: make_sampler(v, tc, train=False) for k, v in vals.items()}

    def validate(m):
        res, flags = {}, {}
        for k, v in vals.items():
            res[k], flags[k] = score(m, make_loader(v, tc["batch_size"], tc["num_workers"], sampler=val_samplers[k]),
                                     device, amp)
        return res, flags

    def show(r):
        return "  ".join(f"{k} CER {r[k]['cer_pct']:.3f}% WER {r[k]['wer_pct']:.3f}%" for k in vals)

    # model
    ck = torch.load(ROOT / a.init, map_location="cpu", weights_only=True)
    if ck.get("charset", cs.CHARSET) != cs.CHARSET:
        sys.exit("STOP: the checkpoint was trained with another character set.")
    model = build_model(mc, device)
    model.load_state_dict(ck["model"])
    ema = Ema(model, a.ema)
    opt, sched = build_optim(model, tc, total, device)
    step = TrainStep(model, opt, sched, torch.amp.GradScaler("cuda", enabled=amp), device, amp, float(tc["grad_clip"]))

    if a.check:
        train_mode(model, a.bn)
        for i, batch in enumerate(make_loader(train_ds, tc["batch_size"], 0, sampler=sampler)):
            log(f"test step {i + 1}: loss {float(step(batch)):.4f}")
            ema.update(model)
            if i == 2:
                break
        log(f"CHECK PASSED. The full run has {total} steps. Nothing was written.")
        return 0

    base, base_flags = validate(model)
    log(f"starting model: {show(base)}")
    save_args = {k: v for k, v in vars(a).items() if k not in ("check", "allow_cpu")}
    report = {"result": "INCOMPLETE", "init_sha256": digest, "args": save_args, "steps": total,
              "excluded_labels": len(excluded), "starting_model": base, "candidates": []}

    def write_report():
        (out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    (out / "excluded_labels.tsv").write_text("".join(f"{n}\t{t}\n" for n, t in excluded), encoding="utf-8")
    write_report()
    marks = {round(total * (i + 1) / a.evals) for i in range(a.evals)}
    best = None
    train_mode(model, a.bn)
    t0, acc, n = time.time(), torch.zeros((), device=device), 0
    for i, batch in enumerate(make_loader(train_ds, tc["batch_size"], tc["num_workers"], sampler=sampler), 1):
        if batch is not None:
            acc += torch.nan_to_num(step(batch), nan=0.0, posinf=0.0); n += 1
            ema.update(model)
        if i % 200 == 0:
            left = (time.time() - t0) / i * (total - i) / 60
            log(f"step {i}/{total}  loss {float(acc) / max(1, n):.4f}  about {left:.0f} min of training left")
            acc.zero_(); n = 0
        if i in marks:
            for kind, m in (("raw", model), ("ema", ema.model)):
                res, flags = validate(m)
                ok = accepted(res, base, a.print_tolerance)
                pairs = list(zip(base_flags["handwriting"], flags["handwriting"]))
                fixed, broken = sum(y and not x for x, y in pairs), sum(x and not y for x, y in pairs)
                c = dict(step=i, weights=kind, passes_rule=ok, fixed=fixed, broken=broken, p=mcnemar(fixed, broken), **res)
                report["candidates"].append(c)
                new = ok and (best is None or res["handwriting"]["cer_pct"] < best["handwriting"]["cer_pct"])
                if new:
                    best = c
                    torch.save({"model": m.state_dict(), "charset": cs.CHARSET, "model_args": ck["model_args"],
                                "epoch": f"finetune step {i} ({kind})", "config": cfg, "finetune": report["args"],
                                "init_sha256": digest, "metrics": res}, out / "best.pth")
                log(f"step {i} {kind}: {show(res)}  fixed {fixed} broke {broken}"
                    + ("  -> best.pth" if new else "  (passes)" if ok else "  (does not pass)"))
                write_report()
            train_mode(model, a.bn)
    report["result"] = "IMPROVED ON VALIDATION" if best else "NOT IMPROVED"
    if best:
        report["best"], report["best_sha256"] = best, sha256(out / "best.pth")
        log(f"IMPROVED ON VALIDATION: {show(best)}  (start: {show(base)})  fixed {best['fixed']}, broke "
            f"{best['broken']}, p = {best['p']:.3g}")
        if best["p"] >= 0.05:
            log("The change in whole words is within chance (p >= 0.05). Do not claim it as an improvement yet.")
    else:
        log("NOT IMPROVED: keep Experiment 002-A. No best.pth was written.")
    write_report()
    log(f"finished in {(time.time() - t0) / 60:.0f} min. Report: {a.out}/result.json")
    return 0


if __name__ == "__main__":   # required on Windows (DataLoader workers use spawn)
    sys.exit(main())
