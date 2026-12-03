# K-12 Math Misconception Detection

We built a system for [CoLearn’s Kaggle challenge](https://www.kaggle.com/competitions/misconception-detection-in-k-12-student-math-workings) that reads a student’s handwritten math solution and predicts **the underlying mistake**. It takes a photo, the question, and the answer key, then returns the three most likely misconception codes. The models run locally using open weights.

For example, if a student writes `2/7 + 1/3 = (2+1)/(7+3) = 3/10`, the intermediate step reveals the likely misconception. The student added the numerators and denominators separately.

[Technical writeup](WRITEUP.md) · [Training and reproduction guide](REPRODUCE.md) · [Archived submissions](submissions/)

![Pipeline diagram showing handwritten work flowing through OCR, diagnosis models, text and retrieval signals, and an image classifier. LightGBM combines the predictions and returns the top three codes.](assets/writeup/01-pipeline.png)

## Results

Kaggle scores the ranked predictions using **MAP@3**. A correct code earns more credit at rank one than at rank two or three.

| Submission | Public MAP@3 | Private MAP@3 | Record |
| --- | ---: | ---: | --- |
| Reasoning stack + semantic retrieval | 0.726 | — | [Archived CSV](submissions/07_reasoning_stack_plus_retrieval__LB_0.726__BEST.csv) |
| Three-reasoner stack with DeepSeek R1 | 0.73883 | — | [Architecture notes](ARCHITECTURE.md) |
| Image-classifier stack, 10-seed bag | **0.77550** | 0.78202 | [Team submission record](WRITEUP.md#what-moved-the-leaderboard) |
| Image-classifier stack, seed 1 | 0.77333 | **0.78456** | [Team submission record](WRITEUP.md#what-moved-the-leaderboard) |

The two best scores came from different submissions. The newer training code reconstructs the later pipeline with documented defaults. The original checkpoints, exact run settings, and CSVs for those two submissions are unavailable in this repo. [Reproduction guide](REPRODUCE.md)

## How it works

1. **Read the handwriting.** OCR copies the original steps, including mistakes, into a structured transcript. We added a LoRA-adapted OCR stage in later runs.
2. **Suggest likely causes.** Qwen and DeepSeek reason over the question and the working. Later experiments added image-enabled Gemma and a direct image classifier. Historical code frequencies, TF–IDF, and similar labelled solutions provide additional votes.
3. **Rank the codes.** LightGBM learns which candidates to trust from the source scores, ranks, and answer checks. It returns the top three for the submission CSV. [Ranking details and equations](WRITEUP.md#how-the-lightgbm-ranker-learns-to-order-codes)

## Reproducing

The runnable reconstruction covers **LoRA-OCR, re-diagnosis, semantic retrieval, image-classifier training, and multi-seed stacking**. Bring the competition data and images and the local model checkpoints. The guide lists the required environments, commands, and output files. [Start with the reproduction guide](REPRODUCE.md)

| What to explore | Where to look |
| --- | --- |
| Design decisions, diagrams, and experiments | [`WRITEUP.md`](WRITEUP.md) |
| Training scripts and reusable run settings | [`src/`](src/) · [`configs/`](configs/) |
| Running the diagnosis stages | [`orchestration/`](orchestration/) |
| Earlier Kaggle outputs | [`submissions/`](submissions/) |
