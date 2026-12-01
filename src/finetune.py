"""Phase 1: finetune the overfit baseline on new classes and compare before/after.

Usage:  python dreaming/finetune.py --config dreaming/finetune.yaml [--ks 10] [--seeds 0]

Experiments (set in the config):
  A  deer only        B  wolf only        C  deer + wolf

Each run: load the baseline, expand the head from K to K+n outputs (old weights copied), finetune on
k images per new class, then measure everything again. Layout:
  out_dir/<exp>_k<k>/seed<s>/history.csv   finetune curves (known_test_* and new_test_* every log step)
  out_dir/<exp>_k<k>/seed<s>/metrics.json  before / after metrics for that run
  out_dir/summary.csv                      one row per run, before_* and after_* columns
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline import CIFAR_NAMES, confidence_stats, predict, select  # noqa: E402
from custom_data import assert_no_leak, fewshot_split, image_fingerprints, load_spec_images  # noqa: E402
from dreamreplay.data import load_splits, make_loader  # noqa: E402
from dreamreplay.models import build_model  # noqa: E402
from dreamreplay.train import build_optimizer, fit  # noqa: E402
from dreamreplay.utils import get_device, load_config, set_seed  # noqa: E402


# ---- small dataset / model helpers ---------------------------------------------------------
def relabel(ds: TensorDataset, idx: int) -> TensorDataset:
    x = ds.tensors[0]
    return TensorDataset(x, torch.full((len(x),), idx, dtype=torch.long))


def concat(dss: list[TensorDataset]) -> TensorDataset:
    return TensorDataset(torch.cat([d.tensors[0] for d in dss]), torch.cat([d.tensors[1] for d in dss]))


def replay_sample(ds: TensorDataset, num_known: int, per_class: int, seed: int) -> TensorDataset:
    """`per_class` images of every known class from the baseline's own training subset."""
    x, y = ds.tensors
    gen = torch.Generator().manual_seed(seed)
    keep = []
    for c in range(num_known):
        idx = (y == c).nonzero(as_tuple=True)[0]
        keep.append(idx[torch.randperm(len(idx), generator=gen)[:per_class]])
    keep = torch.cat(keep)
    return TensorDataset(x[keep], y[keep])


def load_base_model(path: str, sp, device):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["cfg"], sp.in_channels, len(ck["known"]), sp.image_size).to(device)
    model.load_state_dict(ck["state_dict"])
    return model, ck["known"]


def expand_head(model: nn.Module, n_new: int) -> nn.Module:
    """Grow the last Linear from K to K+n outputs; old rows are copied, new rows start fresh."""
    old = model.head[-1]
    new = nn.Linear(old.in_features, old.out_features + n_new).to(old.weight.device)
    with torch.no_grad():
        new.weight[: old.out_features] = old.weight
        new.bias[: old.out_features] = old.bias
        new.bias[old.out_features :] = 0.0
    model.head[-1] = new
    return model


# ---- measurement ---------------------------------------------------------------------------
def measure(model, class_names: list[str], trained: dict[str, int], sets: dict, device, num_known: int) -> dict:
    """Everything in the before/after table, for a model with len(class_names) outputs.

    `trained` maps a set name to the output index that counts as correct: the new classes after
    finetuning, plus any control sets (known-class photos from the wolf's source). Known-class
    accuracy uses the argmax over *all* outputs; the `masked` variant restricts to the old outputs
    to separate "the new class steals predictions" from "the features were damaged".
    """
    m = {"known": {}, "known_masked": {}, "sets": {}}
    probs = predict(model, sets["known_test"], device)
    y = sets["known_test"].tensors[1]
    pred, pred_m = probs.argmax(1), probs[:, :num_known].argmax(1)
    m["known_to_new"] = (pred >= num_known).float().mean().item()  # known images claimed by a new class
    old_probs = probs[:, :num_known] / probs[:, :num_known].sum(1, keepdim=True)  # softmax over old outputs only
    m["known_conf"] = {}
    for i in range(num_known):
        sel = y == i
        m["known"][class_names[i]] = (pred[sel] == i).float().mean().item()
        m["known_masked"][class_names[i]] = (pred_m[sel] == i).float().mean().item()
        # Confidence on images of this class: p_true = mean probability of the correct class,
        # conf = mean max-probability (how sure the model is of whatever it predicts), split by right/wrong.
        maxp = probs[sel].max(1).values
        wrong = pred[sel] != i
        c = {"p_true": probs[sel][:, i].mean().item(),
             "p_true_masked": old_probs[sel][:, i].mean().item(),
             "conf": maxp.mean().item()}
        if wrong.any():
            c["conf_wrong"] = maxp[wrong].mean().item()
        if (~wrong).any():
            c["conf_correct"] = maxp[~wrong].mean().item()
        m["known_conf"][class_names[i]] = c

    for key, ds in sets.items():
        if key == "known_test":
            continue
        probs = predict(model, ds, device)
        dist = torch.bincount(probs.argmax(1), minlength=len(class_names)).float() / len(probs)
        r = {**confidence_stats(probs), "predicted_as": {n: dist[i].item() for i, n in enumerate(class_names)}}
        if key in trained:
            r["acc"] = dist[trained[key]].item()
            r["p_true"] = probs[:, trained[key]].mean().item()
        m["sets"][key] = r

    # Known images claimed by each new class, per known class: dog_as_wolf, cat_as_deer, ...
    m["known_as_new"] = {}
    for i, name in enumerate(class_names[:num_known]):
        sel = y == i
        for j in range(num_known, len(class_names)):
            m["known_as_new"][f"{name}_as_{class_names[j]}"] = (pred[sel] == j).float().mean().item()
    return m


def flatten(m: dict) -> dict:
    out = {f"{n}_acc": v for n, v in m["known"].items()}
    out["known_mean_acc"] = statistics.mean(m["known"].values())
    out["known_mean_acc_masked"] = statistics.mean(m["known_masked"].values())
    out["known_to_new"] = m["known_to_new"]
    out.update(m["known_as_new"])
    for n, c in m["known_conf"].items():
        for kk, v in c.items():
            out[f"{n}_{kk}"] = v
    out["known_mean_conf"] = statistics.mean(c["conf"] for c in m["known_conf"].values())
    out["known_mean_p_true"] = statistics.mean(c["p_true"] for c in m["known_conf"].values())
    for key, r in m["sets"].items():
        if "acc" in r:
            out[f"{key}_acc"] = r["acc"]
            out[f"{key}_p_true"] = r["p_true"]
        if key != "non_animal":
            for c, p in r["predicted_as"].items():
                out[f"{key}_as_{c}"] = p
        out[f"{key}_conf"] = r["mean_max_prob"]
        out[f"{key}_entropy"] = r["mean_entropy"]
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


# ---- main ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="finetune.yaml")
    ap.add_argument("--ks", type=int, nargs="+", default=None, help="override few-shot sizes")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="override few-shot seeds")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--replay", type=int, default=None, help="override replay_per_class")
    ap.add_argument("--freeze", action="store_true", help="freeze conv features (train head only)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--oversample_new", action="store_true", help="repeat new-class images up to replay size")
    ap.add_argument("--out_dir", default=None, help="override out_dir (use one per setting)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.replay is not None:
        cfg["replay_per_class"] = args.replay
    if args.freeze:
        cfg["freeze_features"] = True
    if args.oversample_new:
        cfg["oversample_new"] = True
    if args.lr:
        cfg["optimizer"]["lr"] = args.lr
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    base = load_config(cfg["baseline_config"])  # single source of truth for data / classes
    ks = args.ks or cfg["ks"]
    seeds = args.seeds or cfg["seeds"]
    epochs = args.epochs or cfg["train"]["epochs"]

    device = get_device(base["device"])
    known = base["classes"]["known"]
    remap = {c: i for i, c in enumerate(known)}
    K = len(known)
    known_names = [CIFAR_NAMES[c] for c in known]

    ckpt = cfg.get("checkpoint") or str(Path(base["out_dir"]) / f"seed{base['seed']}" / "model.pt")
    sp = load_splits(base["data"]["name"], base["data"]["train_size"], base["data"]["val_size"],
                     base["data"]["root"], base["seed"])
    known_test = select(sp.test, known, remap)
    known_train = select(sp.train, known, remap)

    # Pool = where few-shot images are drawn from; test = fixed held-out images of the class.
    pools = {}
    for name, spec in base["classes"]["targets"].items():
        if spec["source"] in ("folder", "kaggle"):
            try:
                ds = load_spec_images(spec, sp.image_size, stats=base["data"]["name"])
            except FileNotFoundError as err:
                print(f"WARNING: skipping target {name!r}: {err}")
                continue
            n_test = max(1, int(len(ds) * cfg["folder_holdout"]))
            pool, test = fewshot_split(ds, len(ds) - n_test, seed=0)  # fixed split, independent of run seed
        else:
            pool, test = select(sp.train, spec["ids"]), select(sp.test, spec["ids"])
        pools[name] = (pool, test)
        print(f"target {name}: pool={len(pool)} (few-shot source)  test={len(test)}")

    # Controls: known-class images from the wolf's source. Accuracy = fraction predicted as that class.
    controls = {}
    for name, spec in base["classes"].get("controls", {}).items():
        try:
            ds = load_spec_images(spec, sp.image_size, stats=base["data"]["name"])
        except FileNotFoundError as err:
            print(f"WARNING: skipping control {name!r}: {err}")
            continue
        controls[name] = (ds, known_names.index(spec["class"]))
        print(f"control {name}: {len(ds)} images, known class {spec['class']!r}")
    control_idx = {n: i for n, (_, i) in controls.items()}

    probe_ids = base["classes"]["probe"]
    probe_name = "+".join(CIFAR_NAMES[c] for c in probe_ids)
    sets = {"known_test": known_test,
            **{n: test for n, (_, test) in pools.items()},
            **{n: ds for n, (ds, _) in controls.items()},
            probe_name: select(sp.test, probe_ids),
            "non_animal": select(sp.test, base["classes"]["non_animal"])}

    # Fingerprints of everything we evaluate on (test sets, probe, non-animals and the Kaggle dog
    # control). Each run proves none of its finetuning images appears in any of them.
    held_fps = {k: image_fingerprints(ds) for k, ds in sets.items()}

    base_model, ck_known = load_base_model(ckpt, sp, device)
    assert ck_known == known, "checkpoint classes differ from baseline config"
    before = flatten(measure(base_model, known_names, control_idx, sets, device, K))
    print("\nbefore:", {k: round(v, 3) for k, v in before.items() if k.endswith("_acc")})

    out_dir = Path(cfg["out_dir"])
    summary, per_cell = [], {}
    for exp, new_names in cfg["experiments"].items():
        if any(n not in pools for n in new_names):
            print(f"WARNING: skipping experiment {exp}: missing data for {new_names}")
            continue
        class_names = known_names + list(new_names)
        trained = {n: K + i for i, n in enumerate(new_names)}
        control = not new_names  # replay-only control: same procedure, no new class
        for k in (ks[:1] if control else ks):
            if new_names and k >= min(len(pools[n][0]) for n in new_names):
                print(f"WARNING: skipping {exp} k={k}: larger than the few-shot pool")
                continue
            for seed in seeds:
                print(f"\n=== {exp} ({'+'.join(new_names)})  k={k}  seed={seed} ===")
                set_seed(seed)
                model, _ = load_base_model(ckpt, sp, device)
                expand_head(model, len(new_names))
                if cfg["freeze_features"]:
                    model.features.requires_grad_(False)

                parts = [relabel(fewshot_split(pools[n][0], k, seed)[0], i) for n, i in trained.items()]
                if cfg["replay_per_class"]:
                    if cfg.get("oversample_new"):  # repeat new images so each class has ~equal weight
                        parts = parts * max(1, cfg["replay_per_class"] // k)
                    parts.append(replay_sample(known_train, K, cfg["replay_per_class"], seed))
                if not parts:
                    raise ValueError("control experiment needs replay_per_class > 0")
                train = concat(parts)
                assert_no_leak(train, held_fps)  # controls (e.g. kaggle_dog) are never trained on
                print(f"finetune set: {len(train)} images, disjoint from all eval/control sets {list(held_fps)}")
                eval_loaders = {"known_test": make_loader(known_test, 1000, shuffle=False),
                                # accuracy on the finetuning set itself: separates "not fitted" from "not generalized"
                                "ft_train": make_loader(train, 1000, shuffle=False)}
                if trained:
                    new_test = concat([relabel(pools[n][1], i) for n, i in trained.items()])
                    eval_loaders["new_test"] = make_loader(new_test, 1000, shuffle=False)

                history = fit(
                    model,
                    make_loader(train, cfg["train"]["batch_size"], shuffle=True, seed=seed),
                    eval_loaders,
                    build_optimizer(model, cfg["optimizer"]), epochs, device,
                    phase=f"{exp}_k{k}", log_every=cfg["train"]["log_every"],
                )
                detail = measure(model, class_names, {**control_idx, **trained}, sets, device, K)
                after = flatten(detail)

                run_dir = out_dir / f"{exp}_k{k}" / f"seed{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                write_csv(run_dir / "history.csv", history)
                (run_dir / "metrics.json").write_text(json.dumps({"before": before, "after": after,
                                                                  "after_detail": detail}, indent=2))
                summary.append({"experiment": exp, "k": k, "seed": seed,
                                **{f"before_{a}": b for a, b in before.items()},
                                **{f"after_{a}": b for a, b in after.items()}})
                per_cell.setdefault((exp, k), []).append(after)
        if control:
            for k in ks[1:]:
                per_cell[(exp, k)] = per_cell[(exp, ks[0])]

    if not summary:
        print("nothing ran")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "summary.csv", summary)

    # ---- Console table: the before/after table, mean over seeds, one block per k ------------
    rows = [f"{n}_acc" for n in known_names] + [f"{n}_acc" for n in controls] + [f"{n}_acc" for n in pools]
    rows += [f"{probe_name}_as_{c}" for c in known_names + list(pools)]
    if "wolf" in pools and "dog" in known_names:
        rows += ["wolf_as_dog", "dog_as_wolf"]
        rows += [f"{n}_as_wolf" for n in controls]
    rows += [f"{n}_conf" for n in known_names] + [f"{n}_p_true" for n in known_names] + ["known_mean_conf"]
    rows += [f"{n}_p_true" for n in controls] + [f"{n}_p_true" for n in pools]
    rows += ["known_mean_acc_masked", "known_to_new", "non_animal_conf"]
    exps = [e for e in cfg["experiments"] if any((e, k) in per_cell for k in ks)]

    def cell(v):
        return "-" if v is None else f"{v:.3f}"

    for k in sorted({k for _, k in per_cell}):
        print(f"\n===== k={k} per new class (mean over seeds {seeds}) =====")
        print(f"{'metric':22s}{'before':>8s}" + "".join(f"{e:>8s}" for e in exps))
        for r in rows:
            vals = []
            for e in exps:
                v = [a[r] for a in per_cell.get((e, k), []) if r in a]
                vals.append(statistics.mean(v) if v else None)
            print(f"{r:22s}{cell(before.get(r)):>8s}" + "".join(f"{cell(v):>8s}" for v in vals))
    # ---- Confidence vs accuracy: did the model get MORE sure while getting LESS right? ----
    def avg(cells, key):
        v = [a[key] for a in cells if key in a]
        return statistics.mean(v) if v else None

    print("\n===== known classes: change after finetuning (after - before, mean over seeds) =====")
    print("d_conf = mean max-prob, d_ptrue = mean prob of the correct class;  OVERCONFIDENT = conf up, acc down")
    print(f"{'exp k class':18s}{'d_acc':>8s}{'d_conf':>8s}{'d_ptrue':>9s}  flag")
    for k in sorted({k for _, k in per_cell}):
        for e in exps:
            cells = per_cell.get((e, k))
            if not cells:
                continue
            for n in known_names + ["known_mean"]:
                a_acc = f"{n}_acc" if n != "known_mean" else "known_mean_acc"
                a_conf = f"{n}_conf" if n != "known_mean" else "known_mean_conf"
                a_pt = f"{n}_p_true" if n != "known_mean" else "known_mean_p_true"
                d = [None if avg(cells, a) is None or before.get(a) is None else avg(cells, a) - before[a]
                     for a in (a_acc, a_conf, a_pt)]
                flag = "OVERCONFIDENT" if d[0] is not None and d[1] is not None and d[0] < 0 < d[1] else ""
                cells_txt = "".join(f"{('-' if v is None else format(v, '+.3f')):>{w}s}" for v, w in zip(d, (8, 8, 9)))
                print(f"{e + ' k=' + str(k) + ' ' + n:18s}{cells_txt}  {flag}")
    print(f"\nsaved {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
