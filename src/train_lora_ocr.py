"""Fit literal handwriting OCR adapters and export fold-held-out and test transcriptions."""
import gc
import json

import pandas as pd

from answer_parsing import lines_and_final, strip_notes
from common import ROOT, folds, load
from training_common import (
    ConfigParser,
    add_training_options,
    check_training_options,
    fit_model,
    positive_int,
    prediction_device,
    save_jsonl,
    training_run,
)
from transcribe_workings import IMG, PROMPT, load_image


def reference(raw):
    if pd.isna(raw):
        return None
    lines, final = lines_and_final(strip_notes(raw))
    if not lines:
        return None
    return "\n".join([*(f"L{i} | {text}" for i, text in enumerate(lines, start=1)),
                      f"FINAL | {final or 'none'}"])


def examples(frame, split):
    return [
        {
            "trace_id": row.trace_id,
            "image": IMG / split / row.image_file,
            "question": row.question_text,
            "target": reference(getattr(row, "transcription_steps", None)),
        }
        for row in frame.itertuples(index=False)
    ]


def user_message(example):
    return [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": PROMPT.format(question=example["question"])},
    ]}]


class OCRBatch:
    def __init__(self, processor, max_pixels):
        self.processor = processor
        self.max_pixels = max_pixels

    def encode(self, messages, images, generation_prompt):
        texts = [
            self.processor.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=generation_prompt,
            )
            for conversation in messages
        ]
        return self.processor(text=texts, images=images, padding=True, return_tensors="pt")

    def __call__(self, batch):
        images = [load_image(row["image"], self.max_pixels) for row in batch]
        prompts = [user_message(row) for row in batch]
        conversations = [
            prompt + [{"role": "assistant", "content": [{"type": "text", "text": row["target"]}]}]
            for prompt, row in zip(prompts, batch)
        ]
        self.processor.tokenizer.padding_side = "right"
        encoded = self.encode(conversations, images, False)
        prefixes = self.encode(prompts, images, True)
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        for index, mask in enumerate(prefixes["attention_mask"]):
            count = int(mask.sum())
            prompt_ids = prefixes["input_ids"][index, :count]
            if not prompt_ids.equal(encoded["input_ids"][index, :count]):
                raise ValueError("The OCR chat template did not preserve the generation prompt as a token prefix.")
            labels[index, :count] = -100
            if not (labels[index] != -100).any():
                raise ValueError("The OCR target supplied no assistant tokens.")
        encoded["labels"] = labels
        return encoded

    def predict(self, model, records, args, device):
        import torch

        self.processor.tokenizer.padding_side = "left"
        model.to(device)
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(records), args.predict_batch_size):
                batch = records[start:start + args.predict_batch_size]
                images = [load_image(row["image"], self.max_pixels) for row in batch]
                encoded = self.encode([user_message(row) for row in batch], images, True).to(device)
                tokens = model.generate(
                    **encoded, do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=True,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                )
                texts = self.processor.batch_decode(
                    tokens[:, encoded["input_ids"].shape[1]:].cpu(),
                    skip_special_tokens=True, clean_up_tokenization_spaces=False,
                )
                for row, text in zip(batch, texts):
                    yield {"trace_id": row["trace_id"], "text": text.strip()}


def fit_and_export(folder, fit_rows, predict_rows, batch, args, device):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Qwen2_5_VLForConditionalGeneration, set_seed

    cache = folder / "ocr.jsonl"
    if not cache.exists():
        set_seed(args.seed)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True,
            dtype=torch.bfloat16 if args.bf16 else torch.float32,
        )
        if (folder / "complete.json").exists():
            model = PeftModel.from_pretrained(model, folder / "model", local_files_only=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM",
            ))
            model.config.use_cache = False
            supervised = [row for row in fit_rows if row["target"] is not None]
            print(f"{folder.name}: {len(supervised)}/{len(fit_rows)} usable gold transcripts", flush=True)
            fit_model(model, supervised, batch, folder, args, gradient_checkpointing=True)
        save_jsonl(cache, batch.predict(model, predict_rows, args, device))
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    records = [json.loads(line) for line in cache.read_text().splitlines()]
    if [row["trace_id"] for row in records] != [row["trace_id"] for row in predict_rows]:
        raise ValueError(f"Trace IDs in {cache} do not match this fold.")
    return records


def main():
    parser = ConfigParser(description=__doc__)
    add_training_options(parser, "Qwen2.5-VL-3B-Instruct", "q9ocr_rebuild", batch=1, learning_rate=1e-4)
    parser.set_defaults(accumulate=8)
    parser.add_argument("--lora-rank", default=16, type=positive_int)
    parser.add_argument("--max-pixels", default=768 * 768, type=positive_int)
    parser.add_argument("--max-new-tokens", default=768, type=positive_int)
    args = parser.parse_args()
    check_training_options(args)

    from transformers import AutoProcessor

    train, test, _ = load()
    train_rows, test_rows = examples(train, "train"), examples(test, "test")
    device = prediction_device(args)
    out = ROOT / "out"
    paths = [out / f"ocr_{split}_{args.tag}.jsonl" for split in ("train", "test")]
    with training_run("ocr", args, paths) as run:
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
        batch = OCRBatch(processor, args.max_pixels)
        oof = {}
        for fold, (tr, va) in enumerate(folds(train)):
            records = fit_and_export(run / f"fold-{fold}", [train_rows[i] for i in tr],
                                     [train_rows[i] for i in va], batch, args, device)
            oof.update((row["trace_id"], row) for row in records)
        save_jsonl(paths[0], (oof[row["trace_id"]] for row in train_rows))
        test_records = fit_and_export(run / "full", train_rows, test_rows, batch, args, device)
        save_jsonl(paths[1], test_records)
    print(f"Saved {len(train_rows)} OOF and {len(test_rows)} test transcriptions to {out}.")


if __name__ == "__main__":
    main()
