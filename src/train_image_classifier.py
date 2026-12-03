"""Train an image-only SigLIP classifier and export a candidate-stack source."""
import gc

import numpy as np

from common import N_FOLDS, ROOT, classes, folds, load, map3, top3, trace_order
from training_common import (
    ConfigParser,
    add_training_options,
    atomic_output,
    check_training_options,
    fit_model,
    prediction_device,
    save_array,
    save_json,
    training_run,
)
from transcribe_workings import IMG, load_image


class ImageBatch:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        import torch

        images = [load_image(row["image"], 1024 * 1024) for row in batch]
        features = self.processor(images=images, return_tensors="pt")
        if "label" in batch[0]:
            features["labels"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
        return features


def predict(model, collator, records, batch_size, device):
    import torch

    model.to(device)
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            features = collator(records[start:start + batch_size]).to(device)
            features.pop("labels", None)
            logits = model(**features).logits
            scores.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(scores)


def fold_predictions(folder, training, validation, test, labels, batch, args, device):
    import torch
    from transformers import AutoConfig, SiglipForImageClassification, set_seed

    path = folder / "scores.npz"
    if not path.exists():
        set_seed(args.seed)
        if (folder / "complete.json").exists():
            model = SiglipForImageClassification.from_pretrained(folder / "model", local_files_only=True)
        else:
            config = AutoConfig.from_pretrained(args.model, local_files_only=True)
            config.num_labels = len(labels)
            config.id2label = dict(enumerate(labels))
            config.label2id = {code: i for i, code in enumerate(labels)}
            config.problem_type = "single_label_classification"
            model = SiglipForImageClassification.from_pretrained(
                args.model, config=config, ignore_mismatched_sizes=True, local_files_only=True,
            )
            fit_model(model, training, batch, folder, args)
        valid = predict(model, batch, validation, args.predict_batch_size, device)
        test_scores = predict(model, batch, test, args.predict_batch_size, device)
        with atomic_output(path, "wb") as file:
            np.savez(file, validation=valid, test=test_scores)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    with np.load(path, allow_pickle=False) as scores:
        return scores["validation"], scores["test"]


def main():
    parser = ConfigParser(description=__doc__)
    add_training_options(parser, "siglip-base-patch16-384", "vlcls_rebuild", batch=8, learning_rate=2e-5)
    parser.add_argument("--only-folds", nargs="+", type=int, choices=range(N_FOLDS),
                        help="train a subset of the five folds and export the completed subset")
    args = parser.parse_args()
    check_training_options(args)

    from transformers import AutoImageProcessor

    train, test, taxonomy = load()
    labels = classes(train, taxonomy)
    label_index = {code: i for i, code in enumerate(labels)}
    training = [
        {"image": IMG / "train" / row.image_file, "label": label_index[row.root_code]}
        for row in train.itertuples(index=False)
    ]
    testing = [{"image": IMG / "test" / name} for name in test["image_file"]]
    out = ROOT / "out" / f"ft_{args.tag}"
    paths = [out.with_name(out.name + suffix) for suffix in ("_oof.npy", "_test.npy", ".json")]
    selected = set(args.only_folds or range(N_FOLDS))
    device = prediction_device(args)
    with training_run("vision", args, paths, subset_option="only_folds") as run:
        processor = AutoImageProcessor.from_pretrained(args.model, use_fast=False, local_files_only=True)
        batch = ImageBatch(processor)
        oof = np.zeros((len(train), len(labels)), dtype=np.float32)
        result = []
        completed = []
        for i, (tr, va) in enumerate(folds(train)):
            folder = run / f"fold-{i}"
            if i not in selected and not (folder / "scores.npz").exists():
                continue
            valid, test_scores = fold_predictions(folder, [training[j] for j in tr], [training[j] for j in va],
                                                   testing, labels, batch, args, device)
            if valid.shape != (len(va), len(labels)) or test_scores.shape != (len(test), len(labels)):
                raise ValueError(f"Unexpected classifier score shape in {folder}.")
            oof[va] = valid
            result.append(test_scores)
            completed.append(i)
            print(f"Fold {i} MAP@3: {map3(train['root_code'].iloc[va], top3(valid, labels)):.4f}", flush=True)
        covered = oof.sum(axis=1) > 0
        score = map3(train["root_code"][covered], top3(oof[covered], labels))
        save_array(paths[0], oof)
        save_array(paths[1], np.mean(result, axis=0))
        save_json(paths[2], {
            "class_order": labels, "train_trace_order": trace_order(train), "test_trace_order": trace_order(test),
            "folds": completed, "oof_rows": int(covered.sum()), "oof_map3": score,
        })
    print(f"Saved {paths[1].name}; classifier OOF {score:.4f} over {covered.sum()}/{len(train)} rows (folds {completed}).")


if __name__ == "__main__":
    main()
