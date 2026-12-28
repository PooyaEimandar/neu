"""Train the learned bot policy: imitation of the scripted bots, then PPO.

The tool build/release/bin/bots plays the matches. This script trains a
float MLP in MLX, quantizes it to the integer network the game runs
(src/neu/world/arena/elimination/policy.h) and writes policy.neub.

    python3 research/arena/train_bots.py imitate --out local/arena/bots-01
    python3 research/arena/train_bots.py ppo --init local/arena/bots-01 --out local/arena/bots-02
    python3 research/arena/train_bots.py check local/arena/bots-01/policy.neub

Linux uses the MLX GPU. On macOS this fit leaves the GPU free.
"""

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import neu  # noqa: E402

TOOL = neu.path("release", "bots")  # --tool overrides it

INPUTS, HIDDEN, OUTPUTS = 80, 64, 48
SCHEMA = 1
# Heads: move, walk, turn, pitch, fire, reload. Must match policy.h.
HEADS = [9, 2, 17, 9, 2, 2]
STARTS = np.cumsum([0] + HEADS)[:-1].tolist()
RECORD = np.dtype(
    [
        ("match", "<u4"),
        ("seat", "u1"),
        ("flags", "u1"),
        ("pad", "<u2"),
        ("tick", "<u4"),
        ("f", "<i2", (INPUTS,)),
        ("a", "u1", (6,)),
        ("pad2", "<u2"),
        ("logp", "<f4"),
        ("reward", "<f4"),
    ]
)
assert RECORD.itemsize == 188

# Evaluation seeds are never trained on.
EVAL_SEED = 1_000_000


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(INPUTS, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, HIDDEN)
        self.l3 = nn.Linear(HIDDEN, OUTPUTS)

    def __call__(self, x):
        # The game clamps hidden activations to [0, 32767 / 256].
        h = mx.clip(self.l1(x), 0.0, 127.99)
        h = mx.clip(self.l2(h), 0.0, 127.99)
        return self.l3(h)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(INPUTS, 128)
        self.l2 = nn.Linear(128, 128)
        self.l3 = nn.Linear(128, 1)

    def __call__(self, x):
        return self.l3(nn.relu(self.l2(nn.relu(self.l1(x)))))[:, 0]


def features(records):
    return records["f"].astype(np.float32) / 256.0


def head_logp(logits, actions):
    """Per-head log-probabilities of the taken actions, summed, and the entropy."""
    total = 0.0
    entropy = 0.0
    for h, (start, n) in enumerate(zip(STARTS, HEADS)):
        lh = logits[:, start : start + n]
        ls = lh - mx.logsumexp(lh, axis=1, keepdims=True)
        total = total + mx.take_along_axis(ls, actions[:, h : h + 1], axis=1)[:, 0]
        entropy = entropy - mx.sum(mx.exp(ls) * ls, axis=1)
    return total, entropy


# --- Quantization and the file format ------------------------------------------


def quantize(policy):
    """Integer layers as the game runs them: int8 rows, Q24 multipliers and biases."""
    layers = []
    for k, layer in enumerate([policy.l1, policy.l2, policy.l3]):
        w = np.array(layer.weight, dtype=np.float64)
        b = np.array(layer.bias, dtype=np.float64)
        s = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
        wq = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
        if k < 2:
            scale = np.rint(s * 2.0**24).astype(np.int64)
            bias = np.rint(b * 256.0 * 2.0**24).astype(np.int64)
        else:
            # Logits in Q32.
            scale = np.rint(s * 2.0**24).astype(np.int64)
            bias = np.rint(b * 2.0**32).astype(np.int64)
        assert scale.max() < 2**31 and np.abs(bias).max() < 2**60
        layers.append((wq, scale.astype(np.int32), bias))
    return layers


def int_logits(layers, f):
    """The game's integer forward pass, bit for bit, on int16 features."""
    x = f.astype(np.int64)
    for k, (wq, scale, bias) in enumerate(layers):
        acc = x @ wq.astype(np.int64).T
        if k < 2:
            x = np.clip((acc * scale + bias + (1 << 23)) >> 24, 0, 32767)
        else:
            return acc * scale.astype(np.int64) + bias
    raise AssertionError


def int_actions(layers, f):
    logits = int_logits(layers, f)
    return np.stack([np.argmax(logits[:, s : s + n], axis=1) for s, n in zip(STARTS, HEADS)], axis=1)


def write_neub(path, layers):
    body = struct.pack("<IHHHHI", 1, INPUTS, HIDDEN, OUTPUTS, 0, SCHEMA)
    for wq, scale, bias in layers:
        body += wq.astype(np.int8).tobytes() + scale.astype("<i4").tobytes() + bias.astype("<i8").tobytes()
    data = b"NEUB" + struct.pack("<I", zlib.crc32(body)) + body
    Path(path).write_bytes(data)
    return len(data)


def read_neub(path):
    data = neu.model(path).read_bytes()
    assert neu.tagged(data, b"NEUB") and struct.unpack_from("<I", data, 4)[0] == zlib.crc32(data[8:])
    at = 24
    layers = []
    for n_in, n_out in [(INPUTS, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, OUTPUTS)]:
        wq = np.frombuffer(data, np.int8, n_in * n_out, at).reshape(n_out, n_in)
        at += n_in * n_out
        scale = np.frombuffer(data, "<i4", n_out, at).astype(np.int64)
        at += 4 * n_out
        bias = np.frombuffer(data, "<i8", n_out, at).astype(np.int64)
        at += 8 * n_out
        layers.append((wq, scale, bias))
    assert at == len(data)
    return layers


def save(policy, out, critic=None, meta=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    policy.save_weights(str(out / "policy.safetensors"))
    if critic is not None:
        critic.save_weights(str(out / "critic.safetensors"))
    size = write_neub(out / "policy.neub", quantize(policy))
    if meta is not None:
        (out / "train.json").write_text(json.dumps(meta, indent=2) + "\n")
    return size


# --- The bots tool ---------------------------------------------------------------


def tool(*args):
    """Run the tool and read its result. What it says about an error goes to
    this terminal."""
    result = subprocess.run([str(TOOL), *map(str, args)], check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout)


def set_tool(path):
    global TOOL
    if path:
        TOOL = Path(path).resolve()


def evaluate(path, matches, seed=EVAL_SEED):
    return tool("eval", path, seed, matches)


# --- Imitation -------------------------------------------------------------------


def imitate(args):
    if sys.platform != "linux":
        mx.set_default_device(mx.cpu)
    work = Path(tempfile.mkdtemp(prefix="bots-imitate-", dir=args.scratch))
    data = work / "scripted.bin"
    print(tool("record", data, args.seed, args.matches, "--every", args.every), flush=True)
    rec = np.fromfile(data, dtype=RECORD)
    data.unlink()
    held = rec["match"] % 10 == 0
    x_all = features(rec)
    a_all = rec["a"].astype(np.int32)
    x, a = mx.array(x_all[~held]), mx.array(a_all[~held])
    xv, av = x_all[held], a_all[held]
    print(f"{len(rec)} records, {held.sum()} held out", flush=True)

    # The scripted bots fire on few ticks. Weigh the rare classes up.
    weights = []
    for s, n in zip(STARTS, HEADS):
        counts = np.bincount(a_all[~held][:, STARTS.index(s)], minlength=n).astype(np.float64)
        w = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1)) ** 0.5, 0.0)
        weights.append(mx.array((w / (w * counts).sum() * counts.sum()).astype(np.float32)))

    mx.random.seed(args.seed)
    policy = Policy()
    mx.eval(policy.parameters())
    opt = optim.Adam(learning_rate=args.lr)

    def loss_fn(model, xb, ab):
        logits = model(xb)
        total = 0.0
        for h, (s, n) in enumerate(zip(STARTS, HEADS)):
            ce = nn.losses.cross_entropy(logits[:, s : s + n], ab[:, h], reduction="none")
            total = total + mx.mean(ce * weights[h][ab[:, h]])
        return total

    step = nn.value_and_grad(policy, loss_fn)
    n = x.shape[0]
    for epoch in range(args.epochs):
        perm = mx.array(np.random.default_rng(epoch).permutation(n))
        t0 = time.time()
        total = 0.0
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i : i + args.batch]
            loss, grads = step(policy, x[idx], a[idx])
            opt.update(policy, grads)
            mx.eval(policy.parameters(), opt.state)
            total += loss.item()
        opt.learning_rate = args.lr * 0.5 * (1 + np.cos(np.pi * (epoch + 1) / args.epochs))
        logits = np.array(policy(mx.array(xv)))
        acc = [float(np.mean(np.argmax(logits[:, s : s + k], axis=1) == av[:, h])) for h, (s, k) in enumerate(zip(STARTS, HEADS))]
        print(f"epoch {epoch}: loss {total / max(1, n // args.batch):.4f} held-out accuracy {np.round(acc, 3).tolist()} {time.time() - t0:.1f}s", flush=True)

    layers = quantize(policy)
    agree = np.mean(int_actions(layers, (xv * 256).astype(np.int16)) == np.stack([np.argmax(logits[:, s : s + k], axis=1) for s, k in zip(STARTS, HEADS)], axis=1), axis=0)
    print("int8 agreement with float per head", np.round(agree, 4).tolist(), flush=True)
    meta = {"stage": "imitation", "matches": args.matches, "seed": args.seed, "every": args.every, "epochs": args.epochs, "records": int(len(rec))}
    size = save(policy, args.out, meta=meta)
    result = evaluate(Path(args.out) / "policy.neub", args.eval_matches)
    meta["eval"] = result
    (Path(args.out) / "train.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out}/policy.neub ({size} bytes)")
    print(json.dumps(result, indent=1))


# --- PPO ---------------------------------------------------------------------------


def advantages(rec, values, gamma, lam):
    """GAE over each seat's trajectory. Records are in tick order within a match."""
    order = np.lexsort((rec["tick"], rec["seat"], rec["match"], rec["file"]))
    adv = np.zeros(len(rec), np.float32)
    r = rec["reward"][order]
    v = values[order]
    done = (rec["flags"][order] & 1) != 0
    gae = 0.0
    next_v = 0.0
    for k in range(len(order) - 1, -1, -1):
        if done[k]:
            gae = 0.0
            next_v = 0.0
        delta = r[k] + gamma * next_v - v[k]
        gae = delta + gamma * lam * gae
        adv[order[k]] = gae
        next_v = v[k]
    return adv


def rollout_seed(it):
    """The first of the 1,000 match seeds of iteration `it`. A long run skips
    everything from EVAL_SEED up to the seeds kept for evaluating by hand."""
    base = 10_000 + it * 1000
    return base if base + 1000 <= EVAL_SEED else base + 9 * EVAL_SEED


def rollouts(path, it, args, work, pool):
    """Matches against the scripted bots on both sides, against itself, and
    against earlier snapshots of itself. Only the trained seats are recorded."""
    base = rollout_seed(it)
    half = args.matches // 2
    plans = [("blue", base, half, path, "scripted", "blue"), ("red", base + 500, half, "scripted", path, "red")]
    if args.self_play > 0:
        plans.append(("self", base + 900, args.self_play, path, path, "both"))
    if args.league > 0 and pool:
        rng = np.random.default_rng(it)
        for k in range(2):
            opponent = pool[rng.integers(len(pool))]
            if k == 0:
                plans.append((f"league{k}", base + 700 + k * 50, args.league // 2, path, opponent, "blue"))
            else:
                plans.append((f"league{k}", base + 700 + k * 50, args.league // 2, opponent, path, "red"))
    files = []
    stats = {}
    for k, (name, seed, count, blue, red, record) in enumerate(plans):
        out = work / f"{name}.bin"
        stats[name] = tool("play", out, seed, count, "--blue", blue, "--red", red, "--sample", "--record", record, "--draw", args.draw)
        rec = np.fromfile(out, dtype=RECORD)
        out.unlink()
        files.append((k, rec))
    dtype = np.dtype(RECORD.descr + [("file", "<u4")])
    total = sum(len(r) for _, r in files)
    rec = np.zeros(total, dtype)
    at = 0
    for k, r in files:
        for name in RECORD.names:
            rec[name][at : at + len(r)] = r[name]
        rec["file"][at : at + len(r)] = k
        at += len(r)
    return rec, stats


def head_to_head(policy, reference, matches, work):
    """Wins minus losses of `policy` against `reference`, half on each side."""
    half = max(1, matches // 2)
    a = tool("play", work / "h2h.bin", EVAL_SEED, half, "--blue", policy, "--red", reference, "--record", "blue")
    b = tool("play", work / "h2h.bin", EVAL_SEED + 500, half, "--blue", reference, "--red", policy, "--record", "red")
    (work / "h2h.bin").unlink()
    return (a["blue"]["win"] - a["blue"]["loss"] + b["red"]["win"] - b["red"]["loss"]) / 2


def ppo(args):
    if sys.platform != "linux":
        mx.set_default_device(mx.cpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="bots-ppo-", dir=args.scratch))
    policy = Policy()
    policy.load_weights(str(Path(args.init) / "policy.safetensors"))
    critic = Critic()
    if (Path(args.init) / "critic.safetensors").exists():
        critic.load_weights(str(Path(args.init) / "critic.safetensors"))
    mx.eval(policy.parameters(), critic.parameters())
    popt = optim.Adam(learning_rate=args.lr)
    copt = optim.Adam(learning_rate=args.critic_lr)
    log = open(out / "train.log", "a")
    # A score can fall below -1: self-play draws and the reference count too.
    best = -math.inf
    history = []
    pool = []
    (work / "pool").mkdir()

    def policy_loss(model, xb, ab, old, advb):
        logits = model(xb)
        logp, ent = head_logp(logits, ab)
        ratio = mx.exp(logp - old)
        clipped = mx.clip(ratio, 1 - args.clip, 1 + args.clip)
        return -mx.mean(mx.minimum(ratio * advb, clipped * advb)) - args.entropy * mx.mean(ent)

    def critic_loss(model, xb, ret):
        return mx.mean((model(xb) - ret) ** 2)

    pstep = nn.value_and_grad(policy, policy_loss)
    cstep = nn.value_and_grad(critic, critic_loss)

    for it in range(args.iters):
        t0 = time.time()
        current = work / "current.neub"
        write_neub(current, quantize(policy))
        if it % args.snapshot_every == 0:
            snap = work / "pool" / f"{it}.neub"
            write_neub(snap, quantize(policy))
            pool.append(snap)
        rec, stats = rollouts(current, it, args, work, pool)
        t1 = time.time()
        x_np = features(rec)
        x = mx.array(x_np)
        values = np.concatenate([np.array(critic(x[i : i + 65536])) for i in range(0, len(rec), 65536)])
        adv = advantages(rec, values, args.gamma, args.lam)
        ret = mx.array(adv + values)
        advn = mx.array(((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32))
        a = mx.array(rec["a"].astype(np.int32))
        old = mx.array(rec["logp"])
        n = len(rec)
        rng = np.random.default_rng(it)
        for epoch in range(args.epochs):
            perm = mx.array(rng.permutation(n))
            for i in range(0, n - args.batch + 1, args.batch):
                idx = perm[i : i + args.batch]
                _, g = pstep(policy, x[idx], a[idx], old[idx], advn[idx])
                popt.update(policy, g)
                _, cg = cstep(critic, x[idx], ret[idx])
                copt.update(critic, cg)
                mx.eval(policy.parameters(), critic.parameters(), popt.state, copt.state)
        t2 = time.time()
        win = (stats["blue"]["blue"]["win"] + stats["red"]["red"]["win"]) / 2
        loss = (stats["blue"]["blue"]["loss"] + stats["red"]["red"]["loss"]) / 2
        line = {"iter": it, "records": n, "win": round(win, 3), "loss": round(loss, 3), "self_draw": round(1 - stats["self"]["blue"]["win"] - stats["self"]["blue"]["loss"], 3) if "self" in stats else None, "reward": float(rec["reward"].sum() / max(1, (rec["flags"] & 1).sum())), "rollout_s": round(t1 - t0, 1), "train_s": round(t2 - t1, 1)}
        if (it + 1) % args.eval_every == 0 or it + 1 == args.iters:
            candidate = out / "checkpoints" / f"{it:04d}"
            save(policy, candidate, critic)
            result = evaluate(candidate / "policy.neub", args.eval_matches)
            ev = result["learned_vs_scripted"]
            line["eval_win"] = ev["win"]
            line["eval_loss"] = ev["loss"]
            own = result["learned_vs_learned"]
            line["eval_self_draw"] = round(1 - own["win"] - own["loss"], 3)
            score = ev["win"] - ev["loss"] - args.draw_penalty * line["eval_self_draw"]
            if args.reference:
                h2h = head_to_head(candidate / "policy.neub", args.reference, args.eval_matches, work)
                line["vs_reference"] = round(h2h, 3)
                score += h2h
            if score > best:
                best = score
                save(policy, out, critic, {"stage": "ppo", "init": str(args.init), "iter": it, "eval": result, "args": vars(args)})
                line["saved"] = True
        history.append(line)
        print(json.dumps(line), flush=True)
        log.write(json.dumps(line) + "\n")
        log.flush()


# --- Checks --------------------------------------------------------------------------


def check(args):
    """The game's network and this file's integer model choose the same actions."""
    layers = read_neub(args.policy)
    with tempfile.TemporaryDirectory(dir=args.scratch) as d:
        out = Path(d) / "play.bin"
        tool("play", out, EVAL_SEED, args.matches, "--blue", args.policy, "--red", args.policy)
        rec = np.fromfile(out, dtype=RECORD)
    ours = int_actions(layers, rec["f"])
    theirs = rec["a"].astype(np.int64)
    same = np.all(ours == theirs, axis=1)
    print(f"{len(rec)} decisions, {same.mean() * 100:.4f}% identical")
    if not same.all():
        sys.exit(1)


def main():
    # Reproduce bots-01 from the project root. Freeze the match runner for the
    # whole run so a rebuild cannot change the rollouts. Imitate the scripted bots,
    # then play against them, the current policy and earlier league checkpoints.
    # cmake --build --preset release --target bots
    # cp build/release/bin/bots build/bots-frozen
    # S=(--scratch build --tool build/bots-frozen)
    # python3 research/arena/train_bots.py "${S[@]}" imitate --out build/bots/imitation --matches 300
    # python3 research/arena/train_bots.py "${S[@]}" ppo --init build/bots/imitation --out \
    #     build/bots/ppo-a --iters 200 --matches 64 --self-play 16
    # python3 research/arena/train_bots.py "${S[@]}" ppo --init build/bots/ppo-a --out \
    #     build/bots/ppo-b --iters 300 --matches 48 --self-play 24 --league 16 --draw -0.5
    # B=build/bots/ppo-b/checkpoints/0299
    # python3 research/arena/train_bots.py "${S[@]}" ppo --init $B --out build/bots/ppo-c --iters \
    #     250 --matches 48 --self-play 24 --league 16 --draw -0.5 --reference $B/policy.neub
    # python3 research/arena/train_bots.py "${S[@]}" check build/bots/ppo-c/checkpoints/0249/policy.neub
    #
    # The reference matches help select a checkpoint. The check command compares
    # every integer action with the game. Copy the chosen checkpoint directory
    # to local/arena/bots-01. For 500 unseen matches, run
    # build/release/bin/bots eval local/arena/bots-01/policy.neub 3000000 500
    # Add --react 43,29 to use the scripted bots' reaction time.
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scratch", default=None, help="Directory for temporary episode files")
    p.add_argument("--tool", default=None, help="A copy of build/release/bin/bots, so rebuilding cannot change a run")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("imitate")
    i.add_argument("--out", required=True)
    i.add_argument("--matches", type=int, default=300)
    i.add_argument("--every", type=int, default=2)
    i.add_argument("--seed", type=int, default=0)
    i.add_argument("--epochs", type=int, default=12)
    i.add_argument("--batch", type=int, default=2048)
    i.add_argument("--lr", type=float, default=2e-3)
    i.add_argument("--eval-matches", type=int, default=200)
    r = sub.add_parser("ppo")
    r.add_argument("--init", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--iters", type=int, default=100)
    r.add_argument("--matches", type=int, default=48)
    r.add_argument("--self-play", type=int, default=12)
    r.add_argument("--draw", type=float, default=0.0, help="Reward of a survivor when time runs out level")
    r.add_argument("--league", type=int, default=0, help="Matches against earlier snapshots per iteration")
    r.add_argument("--snapshot-every", type=int, default=10)
    r.add_argument("--reference", default=None, help="A policy.neub to play head to head at each evaluation")
    r.add_argument("--draw-penalty", type=float, default=0.0, help="Weight of self-play draws when choosing the best")
    r.add_argument("--epochs", type=int, default=3)
    r.add_argument("--batch", type=int, default=4096)
    r.add_argument("--lr", type=float, default=3e-4)
    r.add_argument("--critic-lr", type=float, default=1e-3)
    r.add_argument("--clip", type=float, default=0.2)
    r.add_argument("--entropy", type=float, default=0.003)
    r.add_argument("--gamma", type=float, default=0.995)
    r.add_argument("--lam", type=float, default=0.95)
    r.add_argument("--eval-every", type=int, default=5)
    r.add_argument("--eval-matches", type=int, default=100)
    c = sub.add_parser("check")
    c.add_argument("policy")
    c.add_argument("--matches", type=int, default=20)
    args = p.parse_args()
    set_tool(args.tool)
    {"imitate": imitate, "ppo": ppo, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
