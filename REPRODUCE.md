# Rebuilding the later submission pipeline

This implementation follows the later submission descriptions in [the writeup](WRITEUP.md). It uses Qwen2.5-VL and SigLIP checkpoints for the new training stages and arithmetic mean pooling for the ranker bag. Those choices are defaults for this reconstruction. The original LoRA-OCR and `vlcls` checkpoints, seed list, run commands, `fam1 trans0` implementation, and scored CSVs are unavailable in the public snapshot. New submissions get their own filenames and need a fresh evaluation.

## Inputs and environments

Run commands from the repository root. Supply the competition’s `data/train.csv`, `data/test.csv`, `data/taxonomy_v1.csv`, and images under `data/img/images/{train,test}/`. The training stages use the same five stratified row-level splits as [common.py](src/common.py). Install the dependencies in a clean Python environment. vLLM uses its own environment for diagnosis.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-training.txt
```

Place local checkpoints with their processor or tokenizer files under `models/`, or pass their directories explicitly. The default OCR model is [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), and the default image backbone is [SigLIP Base 384](https://huggingface.co/google/siglip-base-patch16-384). The examples assume a single CUDA GPU with BF16 support. Set `CUDA_VISIBLE_DEVICES` when multiple GPUs are visible. `--cpu` without `--bf16` is suitable for small test checkpoints.

## 1. Train the OCR adapters

```bash
.venv/bin/python src/train_lora_ocr.py @configs/lora_ocr.args --bf16
.venv/bin/python src/evaluate_transcription.py --tag q9ocr_rebuild
```

The training target is the gold line-by-line transcription after removing annotator notes. The loss covers the assistant transcript tokens. The default recipe trains rank-16 LoRA adapters on Qwen language-attention projections for three epochs at a learning rate of `1e-4`, with batch size 1 and eight gradient accumulation steps. Each of five adapters predicts only its held-out training rows. A sixth adapter fits all usable gold transcriptions and generates test OCR. Training checkpoints and adapters live in `out/training/ocr_q9ocr_rebuild/`. The downstream files are `out/ocr_train_q9ocr_rebuild.jsonl` and `out/ocr_test_q9ocr_rebuild.jsonl`.

## 2. Re-diagnose from the new text and build retrieval

```bash
QWEN_MODEL=models/Qwen3.8-27B-FP8 bash orchestration/rebuild_diagnoses.sh

.venv/bin/python src/semantic_retrieval.py \
  --model models/mE5-small --ocr-tag q9ocr_rebuild --tag q9_rebuild
```

The vLLM script runs Qwen with the original image and a 2,048-token reasoning budget, then runs a direct Qwen text pass. Set `R1_MODEL` or `GEMMA_MODEL` alongside `QWEN_MODEL` to add the corresponding local checkpoints. The training diagnosis prompts only draw labelled examples from the fitting side of the row’s fold. The test prompts can use all labelled examples. Outputs retain the original JSONL format under `out/diag_*`. Retrieval writes `out/retr_q9_rebuild_{oof,test}.npy`.

Use fresh diagnosis and retrieval tags when changing the base checkpoint, OCR inputs, or prompts. The unresolved historical sources `ps27qi` and `g4fp8` can be included via `--llm` if their prediction caches are available in the original schema.

## 3. Train the direct image classifier

```bash
.venv/bin/python src/train_image_classifier.py @configs/image_classifier.args --bf16
```

SigLIP takes the student image and predicts the root-code label with a supervised classifier head. The reconstruction fine-tunes the backbone and head together with cross-entropy for three epochs at a learning rate of `2e-5`. Each fold contributes held-out softmax scores and test probabilities. The test matrix averages the completed fold models. The exports are `out/ft_vlcls_rebuild_oof.npy`, `out/ft_vlcls_rebuild_test.npy`, and a metadata JSON recording class order, trace order and completed folds. To run a three-fold experiment, add `--only-folds 0 1 2 --tag vlcls_rebuild_3fold`. These are example fold IDs.

## 4. Fit the bagged candidate ranker and write a CSV

```bash
.venv/bin/python src/stack_ranker.py @configs/bagged_stack.args
```

Pass `--llm q38ti2k_q9ocr_rebuild q38q9_rebuild r1q9_rebuild g4q9_rebuild` after the argument file when all four diagnosis sources are ready. Later CLI arguments override settings from the argument file. The ranker reuses the published LambdaRank candidate features. It fits each seed on the same OOF source features and averages raw ranking scores before choosing the top three. Each CSV in `subs/` has an adjacent JSON with the source tags, seeds, OOF MAP@3, and the evaluated row and fold counts.

For the single-seed path, override the argument file with `--seeds 1 --name sub_rebuilt_vlcls_seed1.csv`. When using the example three-fold classifier, also pass `--ft vlcls_rebuild_3fold --allow-partial-ft`. Ranker fitting and OOF scoring then use the intersection of rows with available classifier scores. This partial-fold score is comparable to a full-fold score only when both runs are evaluated on the same rows.

The OCR and image training commands resume from saved checkpoints and skip completed prediction folds on rerun. Keep input images and checkpoint contents fixed within a run tag. Use a fresh tag after changing the data or training settings.
