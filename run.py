"""COTSeg train/evaluate/predict. Parsing --help imports no model or torch."""
import argparse
import json
from pathlib import Path


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        if config["data"].get(split):
            config["data"][split] = str((path.parent/config["data"][split]).resolve())
    config["training"]["output"] = str((path.parent/config["training"]["output"]).resolve())
    if len(config["class_names"]) != config["model"]["num_classes"]:
        raise ValueError("class_names must match model.num_classes")
    if config["data"]["ignore_index"] != config["loss"]["ignore_index"]:
        raise ValueError("Data and loss ignore_index must agree")
    return config


def seed_worker(worker_id):
    """Top-level callable for Windows DataLoader spawn."""
    import random
    import numpy as np
    import torch
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", default="config.json")
    training.add_argument("--resume")
    evaluation = commands.add_parser("evaluate")
    prediction = commands.add_parser("predict")
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="cuda:0")
    for command in (evaluation, prediction):
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--manifest")
    evaluation.add_argument("--output", default="artifacts/metrics.json")
    prediction.add_argument("--index", type=int, default=0)
    prediction.add_argument("--output", default="artifacts/prediction")
    args = parser.parse_args()

    import os
    import random
    import time
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from cotseg.model import COTSeg
    from cotseg.losses import cotseg_loss
    from cotseg.data import CoverageDataset, assert_disjoint, collate
    from cotseg.metrics import CoverageMetrics

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; install a matching CUDA PyTorch build or explicitly use --device cpu")
        if device.index is None:
            device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use an explicit CPU or CUDA device")

    def dataset(config, manifest, train=False, require_label=True):
        return CoverageDataset(manifest, config["model"]["in_channels"], config["model"]["num_classes"],
                               config["data"], train, require_label)

    def checkpoint(path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != "cotseg_v1":
            raise ValueError("Expected a COTSeg checkpoint")
        return saved

    def capture_rng(generator):
        state = np.random.get_state()
        return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
                "torch": torch.get_rng_state(), "loader": generator.get_state(),
                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}

    def restore_rng(state, generator):
        random.setstate(state["python"])
        n = state["numpy"]
        np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
        torch.set_rng_state(state["torch"])
        generator.set_state(state["loader"])
        if device.type == "cuda":
            if len(state["cuda"]) != torch.cuda.device_count():
                raise ValueError("Resume requires the same visible CUDA device count")
            torch.cuda.set_rng_state_all(state["cuda"])

    def save(state, path):
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def move(batch):
        return [image.to(device) for image in batch["images"]], batch["availability"].to(device)

    @torch.inference_mode()
    def evaluate(model, source, config):
        model.eval()
        meter = CoverageMetrics(config["model"]["num_classes"], len(config["model"]["in_channels"]),
                                config["data"]["ignore_index"])
        # Native-sized evaluation; no random masking, crop or batch padding.
        for batch in DataLoader(source, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate):
            images, available = move(batch)
            output = model(images, available)
            logits = output["logits"]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite evaluation logits")
            prediction = logits.argmax(1).cpu().numpy()[0]
            meter.update(prediction, batch["target"].numpy()[0], batch["availability"].numpy()[0])
        return meter.results()

    if args.command == "train":
        config = load_config(args.config)
        options = config["training"]
        if min(options["epochs"], options["batch_size"]) < 1 or options["workers"] < 0:
            raise ValueError("Invalid training epoch/batch/worker settings")
        if options["lr"] <= 0 or options["weight_decay"] < 0:
            raise ValueError("Invalid AdamW settings")
        if not config["data"].get("val"):
            raise ValueError("Supply a separate fixed-mask validation manifest")
        train_set, val_set = dataset(config, config["data"]["train"], True), dataset(config, config["data"]["val"])
        split_entries = {"train": train_set.rows, "val": val_set.rows}
        if config["data"].get("test"):
            split_entries["test"] = dataset(config, config["data"]["test"]).rows
        assert_disjoint(*split_entries.values())
        output = Path(options["output"])
        if (output/"last.pt").exists() and not args.resume:
            raise FileExistsError("Use --resume or choose a new training.output")
        output.mkdir(parents=True, exist_ok=True)
        random.seed(options["seed"])
        np.random.seed(options["seed"])
        torch.manual_seed(options["seed"])
        if device.type == "cuda":
            torch.cuda.manual_seed_all(options["seed"])
        generator = torch.Generator().manual_seed(options["seed"])
        model_options = {**config["model"], **({"pretrained": False} if args.resume else {})}
        model = COTSeg(**model_options).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options["epochs"])
        start, best = 0, -1.
        if args.resume:
            saved = checkpoint(args.resume)
            for section in ("model", "data", "loss", "class_names"):
                if saved["config"][section] != config[section]:
                    raise ValueError("Resume configuration changed: " + section)
            if saved["split_entries"] != split_entries or saved["device"] != str(device):
                raise ValueError("Resume split membership or device selection changed")
            for key, value in options.items():
                if key != "output" and saved["config"]["training"][key] != value:
                    raise ValueError("Resume training option changed: " + key)
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            restore_rng(saved["rng"], generator)
            start, best = saved["epoch"]+1, saved["best_mIoU"]
        loader = DataLoader(train_set, batch_size=options["batch_size"], shuffle=True,
                            num_workers=options["workers"], collate_fn=collate,
                            generator=generator, worker_init_fn=seed_worker, persistent_workers=False)
        (output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        for epoch in range(start, options["epochs"]):
            model.train()
            begin, loss_sum, samples = time.monotonic(), 0., 0
            for batch in loader:
                supervised = batch["availability"].any(1) & (batch["target"] != config["data"]["ignore_index"])
                if not supervised.any():
                    continue
                images, available = move(batch)
                optimizer.zero_grad(set_to_none=True)
                loss, _ = cotseg_loss(model(images, available), batch["target"].to(device), **config["loss"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss; inspect valid inputs and labels")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                loss_sum += float(loss.detach())*len(images[0])
                samples += len(images[0])
            if not samples:
                raise ValueError("This epoch contains no observed, annotated training pixels")
            result = evaluate(model, val_set, config)
            score = result["overall"]["mIoU"]
            if score is None:
                raise ValueError("Validation contains no observed, annotated pixels")
            improved, best = score > best, max(best, score)
            used_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            state = {"format": "cotseg_v1", "config": config, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "epoch": epoch, "best_mIoU": best, "split_entries": split_entries,
                     "device": str(device), "rng": capture_rng(generator)}
            save(state, output/"last.pt")
            if improved:
                save(state, output/"best.pt")
            record = {"epoch": epoch+1, "loss": loss_sum/samples, "lr": used_lr,
                      "validation": result, "seconds": time.monotonic()-begin}
            with (output/"history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False)+"\n")
            print(json.dumps(record, allow_nan=False), flush=True)
        return

    saved = checkpoint(args.checkpoint)
    config = saved["config"]
    model = COTSeg(**{**config["model"], "pretrained": False}).to(device)
    model.load_state_dict(saved["model"], strict=True)
    manifest = args.manifest or config["data"].get("test") or config["data"]["val"]
    source = dataset(config, manifest, require_label=args.command == "evaluate")
    if args.command == "evaluate":
        assert_disjoint(saved["split_entries"]["train"], source.rows)
        result = evaluate(model, source, config)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        if not 0 <= args.index < len(source):
            raise IndexError("Prediction index outside the manifest")
        batch = collate([source[args.index]])
        images, available = move(batch)
        model.eval()
        with torch.inference_mode():
            output = model(images, available)
            if not torch.isfinite(output["logits"]).all():
                raise FloatingPointError("Nonfinite prediction logits")
            probability = output["logits"].float().softmax(1)
            observed = available.any(1)
            prediction = probability.argmax(1).masked_fill(~observed, config["data"]["ignore_index"])
            probability = probability.masked_fill(~observed[:, None], 0)
        directory = Path(args.output)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory/"prediction.npy", prediction.cpu().numpy()[0])
        np.save(directory/"probability.npy", probability.cpu().numpy()[0])
        np.save(directory/"coverage.npy", available.sum(1).cpu().numpy()[0])
        (directory/"metadata.json").write_text(json.dumps({"id": batch["id"][0], "class_names": config["class_names"],
            "ignore_index": config["data"]["ignore_index"], "checkpoint": str(Path(args.checkpoint).resolve())}, indent=2), encoding="utf-8")
        print(directory.resolve())


if __name__ == "__main__":
    main()
