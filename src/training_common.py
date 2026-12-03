"""Shared output and checkpoint handling for the reconstructed training stages."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
from tempfile import NamedTemporaryFile

import numpy as np

from common import DATA, ROOT


class ConfigParser(argparse.ArgumentParser):
    """Accept reusable shell-style argument files alongside CLI overrides."""

    def __init__(self, **kwargs):
        super().__init__(fromfile_prefix_chars="@", **kwargs)

    def convert_arg_line_to_args(self, line):
        return shlex.split(line, comments=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def safe_tag(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("use letters, digits, underscores, or hyphens")
    return value


def add_training_options(parser, model, tag, batch, learning_rate):
    parser.add_argument("--model", default=str(ROOT / "models" / model), help="local base model directory")
    parser.add_argument("--tag", default=tag, type=safe_tag)
    parser.add_argument("--epochs", default=3, type=positive_int)
    parser.add_argument("--batch-size", default=batch, type=positive_int)
    parser.add_argument("--predict-batch-size", default=batch, type=positive_int)
    parser.add_argument("--learning-rate", default=learning_rate, type=float)
    parser.add_argument("--seed", default=42, type=int, help="training seed; data folds use common.folds")
    parser.add_argument("--accumulate", default=1, type=positive_int)
    parser.add_argument("--bf16", action="store_true", help="use bfloat16 on supported CUDA hardware")
    parser.add_argument("--cpu", action="store_true", help="run on CPU for small checkpoints or validation")


@contextmanager
def atomic_output(path, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    binary = "b" in mode
    encoding = {} if binary else {"encoding": "utf-8"}
    with NamedTemporaryFile(mode=mode, dir=path.parent, delete=False, **encoding) as temporary:
        staging = Path(temporary.name)
        try:
            yield temporary
            temporary.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def save_json(path, data):
    with atomic_output(path, "w") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def save_jsonl(path, rows):
    with atomic_output(path, "w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_array(path, values):
    with atomic_output(path, "wb") as file:
        np.save(file, values, allow_pickle=False)


@contextmanager
def training_run(stage, args, outputs, subset_option=None):
    import fcntl

    folder = ROOT / "out" / "training" / f"{stage}_{args.tag}"
    folder.mkdir(parents=True, exist_ok=True)
    options = {key: value for key, value in vars(args).items() if key != subset_option}
    inputs = {
        name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        for name in ("train.csv", "test.csv", "taxonomy_v1.csv")
    }
    manifest = {"options": options, "data_sha256": inputs}
    path = folder / "run.json"
    with (folder / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"Another job is using {folder}.") from exc
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise SystemExit(f"Configuration or data changed for {args.tag}; choose a fresh --tag.")
        else:
            if any(output.exists() for output in outputs):
                raise SystemExit(f"An export already uses tag {args.tag}; choose a fresh --tag.")
            save_json(path, manifest)
        yield folder


def fit_model(model, dataset, collator, folder, args, gradient_checkpointing=False):
    from transformers import Trainer, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    if not len(dataset):
        raise ValueError(f"No training examples in {folder.name}.")
    work = folder / "checkpoints"
    work.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(work),
            use_cpu=args.cpu,
            bf16=args.bf16,
            seed=args.seed,
            learning_rate=args.learning_rate,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.accumulate,
            gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None,
            label_names=["labels"],
            remove_unused_columns=False,
            save_strategy="epoch",
            save_total_limit=2,
            logging_steps=10,
            report_to=[],
        ),
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(work)))
    trainer.save_model(str(folder / "model"))
    save_json(folder / "complete.json", {"training_rows": len(dataset)})


def check_training_options(args):
    if not Path(args.model).is_dir():
        raise SystemExit(f"Local model directory missing: {args.model}")
    args.model = str(Path(args.model).resolve())
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise SystemExit("--learning-rate must be positive and finite.")
    if args.cpu and args.bf16:
        raise SystemExit("--bf16 requires supported CUDA hardware.")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Run this stage in one process. Select a GPU with CUDA_VISIBLE_DEVICES.")


def prediction_device(args):
    import torch

    if args.bf16 and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise SystemExit("--bf16 requires supported CUDA hardware.")
    if not args.cpu:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")
