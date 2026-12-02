"""Honeypot-guided unlearning, v11 components (opt-in through sanitization_strategy modifiers).

  trigger_inv  The honeypot reconstructs the attacker's REAL trigger from the attacker's own model (which
               only the honeypot holds: it kept receiving it while auditing) by Neural-Cleanse-style
               inversion with the target class it measured, and ships it in the KILL ORDER. Nodes then
               unlearn with that trigger: triggered samples are trained back to their TRUE label
               (relabelling unlearning) instead of ascending on the honeypot's own 4x4 patch, which is
               not the trigger the attacker installed.
  ledger       Every node records, for the last LEDGER_ROUNDS aggregations, each contributor's model and
               FedAvg weight. On conviction the attacker's exact contribution to each recorded aggregate,
               a_r * (theta_att,r - theta_others,r), is subtracted from the current model.
  distill      A collapsed victim is repaired by distillation from its clean neighbours' latest models on
               its own data (keeps its non-IID specialisation) instead of copying their average.

All functions take the Engine and run under its training lock when they modify the model.
"""

import copy
import logging
from collections import OrderedDict, deque

import torch
import torch.nn.functional as F

LEDGER_ROUNDS = 15


# --------------------------------------------------------------------------------------------- data helpers
def _balanced_batch(engine, exclude_label=None, per_class=32, offset=0):
    """Class-balanced batch of this node's own clean data (optionally without one label)."""
    base = engine._local_train_set()
    idx = engine._class_balanced_indices(base, per_class=per_class + offset)
    idx = idx[offset::] if offset else idx
    if exclude_label is not None:
        idx = [i for i in idx if engine._label_of(base, i) != int(exclude_label)]
    if not idx:
        return None, None
    x, y = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(base, idx), batch_size=len(idx))))
    return x, y


def apply_trigger(x, trig):
    m = trig["mask"].to(x.device)
    p = trig["pattern"].to(x.device)
    return (1 - m) * x + m * p


def trigger_target_rate(engine, model=None, per_class=32):
    """Share of this node's balanced non-target samples predicted as the target WITH the recovered trigger."""
    trig = getattr(engine, "_recovered_trigger", None)
    if not trig:
        return None
    x, _ = _balanced_batch(engine, exclude_label=trig["target"], per_class=per_class)
    if x is None:
        return None
    model = model or engine.trainer.model
    device = next(model.parameters()).device
    was = model.training
    model.eval()
    with torch.no_grad():
        r = (model(apply_trigger(x.to(device), trig)).argmax(1) == trig["target"]).float().mean().item()
    if was:
        model.train()
    return r


# --------------------------------------------------------------------------------------------- trigger inversion
def invert_trigger(engine, attacker_state, target, steps=200, lam=0.01, lr=0.1):
    """Neural-Cleanse-style inversion on the attacker's model for a KNOWN target class: find the smallest
    mask m and pattern p such that (1-m)*x + m*p is classified as `target` for clean non-target x."""
    x, _ = _balanced_batch(engine, exclude_label=target, per_class=32)
    if x is None:
        return None
    net = copy.deepcopy(engine.trainer.model).cpu()
    net.load_state_dict({k: v.cpu() for k, v in attacker_state.items()}, strict=False)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    x = x.cpu()
    lo, hi = x.min().item(), x.max().item()
    _, C, H, W = x.shape if x.dim() == 4 else (None, 1, *x.shape[-2:])
    mask_logit = torch.full((1, 1, H, W), -3.0, requires_grad=True)
    pat_logit = torch.zeros((1, C, H, W), requires_grad=True)
    opt = torch.optim.Adam([mask_logit, pat_logit], lr=lr)
    tgt = torch.full((x.shape[0],), int(target), dtype=torch.long)
    for _ in range(steps):
        m = torch.sigmoid(mask_logit)
        p = lo + (hi - lo) * torch.sigmoid(pat_logit)
        xa = (1 - m) * x + m * p
        loss = F.cross_entropy(net(xa.reshape_as(x)), tgt) + lam * m.mean() * H * W / 10.0
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        m = torch.sigmoid(mask_logit)
        p = lo + (hi - lo) * torch.sigmoid(pat_logit)
        asr = (net(((1 - m) * x + m * p).reshape_as(x)).argmax(1) == int(target)).float().mean().item()
        clean = (net(x).argmax(1) == int(target)).float().mean().item()
    return {"mask": m.squeeze(0), "pattern": p.squeeze(0), "target": int(target),
            "asr": asr, "clean_target_rate": clean, "mask_l1": m.mean().item()}


def trigger_to_payload(trig):
    return {"mask": [[round(float(v), 3) for v in row] for row in trig["mask"][0].tolist()],
            "pattern": [[[round(float(v), 3) for v in row] for row in ch] for ch in trig["pattern"].tolist()],
            "target": trig["target"], "asr": round(trig["asr"], 4)}


def trigger_from_payload(d):
    if not d:
        return None
    return {"mask": torch.tensor(d["mask"], dtype=torch.float32).unsqueeze(0),
            "pattern": torch.tensor(d["pattern"], dtype=torch.float32),
            "target": int(d["target"]), "asr": d.get("asr")}


# --------------------------------------------------------------------------------------------- trigger unlearning
async def trigger_unlearn(engine, max_chunks=3, steps_per_chunk=20):
    """Relabelling unlearning with the recovered trigger: train triggered non-target samples to their true
    label (plus the clean samples themselves, to keep utility), verified after each chunk with the trigger
    target rate on the same balanced slice; stop when it is within 3 points of the clean target rate."""
    trig = getattr(engine, "_recovered_trigger", None)
    if not trig:
        return None
    x, y = _balanced_batch(engine, exclude_label=trig["target"], per_class=48)
    if x is None:
        return None
    async with engine.trainning_in_progress_lock:
        model = engine.trainer.model
        device = next(model.parameters()).device
        criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())
        lr = engine.config.participant.get("training_args", {}).get("learning_rate") or getattr(model, "learning_rate", 0.01)
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        x, y = x.to(device), y.to(device)
        xt = apply_trigger(x, trig)
        before = None
        for chunk in range(max_chunks):
            model.eval()
            with torch.no_grad():
                rate = (model(xt).argmax(1) == trig["target"]).float().mean().item()
                clean = (model(x).argmax(1) == trig["target"]).float().mean().item()
            before = rate if before is None else before
            if rate <= clean + 0.03:
                break
            model.train()
            for s in range(steps_per_chunk):
                b = torch.randint(0, len(x), (min(64, len(x)),), device=device)
                opt.zero_grad()
                (criterion(model(xt[b]), y[b]) + criterion(model(x[b]), y[b])).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
        model.eval()
        with torch.no_grad():
            after = (model(xt).argmax(1) == trig["target"]).float().mean().item()
        model.train()
    logging.warning(f"[Unlearn-v11] 🎯 Trigger unlearning: trigger target rate {before:.2%} -> {after:.2%} "
                    f"({chunk + 1} chunk(s) x {steps_per_chunk} steps).")
    return after


# --------------------------------------------------------------------------------------------- aggregation ledger
def record_ledger(engine, updates):
    """Store this aggregation's contributors (model + weight). Called from get_aggregation."""
    if getattr(engine, "_agg_ledger", None) is None:
        engine._agg_ledger = deque(maxlen=LEDGER_ROUNDS)
    entry = {"round": engine.round, "models": {}}
    for addr, (params, weight) in updates.items():
        entry["models"][addr] = ({k: v.detach().to("cpu", copy=True) for k, v in params.items()}, float(weight))
    engine._agg_ledger.append(entry)


async def ledger_unlearn(engine, attacker, max_ratio=0.5):
    """Subtract sum_r a_r * (theta_att,r - theta_others,r) over the recorded aggregations the attacker took
    part in (a_r = its FedAvg share). The correction is clipped to max_ratio of the model norm."""
    ledger = getattr(engine, "_agg_ledger", None)
    if not ledger:
        return 0
    delta, used = None, 0
    for e in ledger:
        if attacker not in e["models"] or len(e["models"]) < 2:
            continue
        att, wa = e["models"][attacker]
        others = {k: v for k, v in e["models"].items() if k != attacker}
        wo = sum(w for _, w in others.values())
        tot = wa + wo
        if tot <= 0 or wo <= 0:
            continue
        a = wa / tot
        for k, v in att.items():
            if not v.dtype.is_floating_point:
                continue
            mean_o = sum(m[k] * (w / wo) for m, w in others.values() if k in m)
            d = a * (v - mean_o)
            if delta is None:
                delta = {}
            delta[k] = delta.get(k, 0) + d
        used += 1
    if not delta:
        return 0
    async with engine.trainning_in_progress_lock:
        model = engine.trainer.model
        state = model.state_dict()
        dn = torch.sqrt(sum((d.float() ** 2).sum() for d in delta.values()))
        mn = torch.sqrt(sum((state[k].float() ** 2).sum() for k in delta))
        scale = min(1.0, (max_ratio * mn / dn).item()) if dn > 0 else 0.0
        new = OrderedDict((k, (v - scale * delta[k].to(v.device, v.dtype)) if k in delta else v) for k, v in state.items())
        model.load_state_dict(new)
    logging.warning(f"[Unlearn-v11] 📒 Ledger unlearning: removed attacker contribution from {used} recorded "
                    f"aggregation(s) (|delta|={dn.item():.4g}, scale={scale:.3g}).")
    return used


# --------------------------------------------------------------------------------------------- distillation
async def distill_from_neighbors(engine, steps=150, T=2.0, alpha=0.3, lr=1e-3):
    """Distil from the clean neighbours' latest models (teachers) into this node's model on its own data."""
    reputation = getattr(engine, "_reputation", None)
    excluded = set(getattr(engine, "_cleanup_set", ()) or ()) | set(getattr(reputation, "permanently_blocked", None) or ()) \
        | set(getattr(engine, "blacklist", None) or ()) | {engine.addr}
    states = [m for src, (m, _) in engine._last_neighbor_models.items() if src not in excluded]
    if not states:
        return []
    async with engine.trainning_in_progress_lock:
        model = engine.trainer.model
        device = next(model.parameters()).device
        teachers = []
        for s in states:
            t = copy.deepcopy(model)
            t.load_state_dict({k: v.to(device) for k, v in s.items()}, strict=False)
            t.eval()
            teachers.append(t)
        base = engine._local_train_set()
        loader = torch.utils.data.DataLoader(base, batch_size=getattr(engine.trainer.datamodule, "batch_size", 32), shuffle=True)
        # Adam: a collapsed model sits far from any useful solution and plain SGD at the training LR
        # barely moves it in a bounded number of steps (offline test: 30 SGD steps, 15.6% -> 15.2%).
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        done = 0
        while done < steps:
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                with torch.no_grad():
                    tp = sum(F.softmax(t(xb) / T, dim=1) for t in teachers) / len(teachers)
                out = model(xb)
                loss = alpha * F.cross_entropy(out, yb) + (1 - alpha) * T * T * F.kl_div(
                    F.log_softmax(out / T, dim=1), tp, reduction="batchmean")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                done += 1
                if done >= steps:
                    break
        del teachers
    logging.warning(f"[Unlearn-v11] 🧑‍🏫 Distillation from {len(states)} clean neighbour model(s), {steps} steps.")
    return len(states)


# --------------------------------------------------------------------------------------------- v12: synchronized head reset
async def synchronized_head_reset(engine, seed, steps=150, lr=1e-3, deep=True, full=False):
    """Honeypot-coordinated forgetting of the backdoor mapping: every node re-initialises its dense (Linear)
    layers with the SAME seed shipped in the KILL ORDER / hint flood, then retrains them (with the rest of the
    network) on its own clean data. Convolutional feature extractors are kept, so learned representations are
    preserved; the trigger->target association, which lives in the classifier, is erased. With deep=True (the
    default) the last convolutional layer is reset too: in NEBULA (CIFAR10 X trigger) the rest of the network's
    ASR went 78% -> 4-8% within 3 rounds (dense only: 61% -> ~14% for 8 rounds), and it is what resists the
    adaptive frozen-head attacker that hides the trigger in the features.

    Offline evidence (CIFAR10 p=0.2, 20% poisoning, real checkpoints just before conviction, 6 contaminated
    nodes): per-node X-trigger ASR 100% -> 0% in 6/6 with clean accuracy 41-60% -> 59-63%; FedAvg of the 6 reset
    models: ASR 0%, acc 62% with a shared seed, but ASR 100%, acc 36% with per-node seeds -- the reset only works
    when it is coordinated, which is what the honeypot provides. For models without convolutional layers (pure
    MLPs) only the last Linear layer is reset, otherwise it would be a full re-initialisation."""
    async with engine.trainning_in_progress_lock:
        model = engine.trainer.model
        device = next(model.parameters()).device
        linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
        has_conv = any(isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)) for m in model.modules())
        targets = linears if has_conv else linears[-1:]
        if deep and has_conv:
            # Default since 2026-10-27 (the "shallow_reset" modifier keeps only the dense layers; "deep_reset" is
            # accepted as a no-op alias): also the last convolutional layer. Offline (CIFAR10, real checkpoints at the reset
            # round): blend trigger FedAvg ASR 20% -> 14% (dense only) vs 0% (+conv3); adaptive frozen-head
            # attacker 9% -> 43% (dense only: the trigger lives in the features) vs 17% (+conv3).
            convs = [m for m in model.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))]
            targets = targets + convs[-1:]
        if full and has_conv:
            # Dense neighbourhood of the attacker (see HoneypotRoleBehavior.FULL_RESET_DEGREE): the trigger is also
            # encoded in the first convolutional layers of every node and a partial reset rebounds network-wide
            # (DEN p=1.0: X-ASR 9% -> ~35% within 8 rounds offline; all layers: 3-9% for 14 rounds, accuracy back to
            # 57% in 5 rounds and 62-66% in 8-14), so every layer is re-initialised with the shared seed.
            convs = [m for m in model.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))]
            targets = linears + convs
        if not targets:
            return 0
        g = torch.random.fork_rng(devices=[])
        with g:
            torch.manual_seed(int(seed))
            for m in targets:
                m.reset_parameters()
        base = engine._local_train_set()
        loader = torch.utils.data.DataLoader(base, batch_size=getattr(engine.trainer.datamodule, "batch_size", 32), shuffle=True)
        criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        model.train()
        done = 0
        while done < steps:
            for xb, yb in loader:
                opt.zero_grad()
                criterion(model(xb.to(device)), yb.to(device)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
                done += 1
                if done >= steps:
                    break
    logging.warning(f"[Unlearn-v12] 🔄 Synchronized head reset (seed {seed}): re-initialised {len(targets)} layer(s){' (full)' if full else (' (deep)' if deep else '')}, "
                    f"retrained {steps} steps on local clean data.")
    return len(targets)
