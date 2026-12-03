# Finding the mistake that started it

**A multimodal solution for CoLearn’s K–12 math misconception detection challenge**

A student adds $\frac{2}{7}+\frac{1}{3}$ and writes $\frac{2+1}{7+3}=\frac{3}{10}$. The answer key gives $\frac{13}{21}$. A grader can mark the answer wrong from those two numbers. A diagnosis needs the line in between. It shows that the student added the denominators as if fractions could be added component by component.

We built a system that reads handwritten working, proposes a teacher-defined code for the underlying mistake, and ranks the three most likely codes. Our highest public score was **0.77550 MAP@3** with a 10-seed stack that included an image classifier. A separate run using that classifier reached our highest private score of **0.78456 MAP@3**. The two results come from our submission records. The published code captures the earlier architecture and its progression through **0.73883 public MAP@3**. [Competition](https://www.kaggle.com/competitions/misconception-detection-in-k-12-student-math-workings) · [Published architecture](ARCHITECTURE.md)

## The route from handwriting to a ranked diagnosis

![Pipeline diagram showing a handwritten fraction error entering OCR and diagnosis, statistical and retrieval signals, and a direct image classifier. LightGBM combines their predictions into three ranked codes.](assets/writeup/01-pipeline.png)

*Figure 1. The evidence paths used across our submissions. The image classifier and Gemma runs arrived after the public code snapshot.* [Model icons](https://github.com/lobehub/lobe-icons)

Each competition row contains a handwritten-work image, the question, and the answer key. The 1,500 labelled training workings include human transcriptions and a teacher-assigned root code. The taxonomy has 75 misconception codes plus `NONE` for work without a major misconception. Our saved submission contains 3,498 test rows. The final file has two columns, `trace_id` and `root_code`, with three space-separated codes in prediction order. The example above and the figures use invented student work. [Competition](https://www.kaggle.com/competitions/misconception-detection-in-k-12-student-math-workings) · [Saved submission](submissions/07_reasoning_stack_plus_retrieval__LB_0.726__BEST.csv)

With one ground-truth code per row, MAP@3 is the average of the reciprocal rank cut off at three. A first-place match earns $1$, a second-place match $1/2$, and a third-place match $1/3$. A miss earns $0$. Moving a correct code from second to first earns an extra $0.5$ for that row, so the order of the shortlist matters. [Scoring implementation](src/common.py#L38)

$$
\operatorname{MAP@3}=\frac{1}{N}\sum_{i=1}^{N}\begin{cases}
1/r_i & r_i\leq 3\\
0 & \text{otherwise}
\end{cases}
$$

## Reading the work and diagnosing it

### Literal transcription

The published OCR stage runs Qwen’s vision-language model locally through vLLM. The prompt asks it to copy the student’s work into numbered lines and a final-answer field. A preserved mistake such as `L2 | (2+1)/(7+3)` is evidence for the next stage. Replacing it with a valid common-denominator step would hide the misconception. We also built a cleanup pass that recovers formatting variants such as Markdown-wrapped line tags when the parser cannot read them. [Transcription](src/transcribe_workings.py) · [Cleanup](src/clean_transcription.py)

We evaluated OCR on the parsed transcription that actually reaches the diagnoser. Character error rate divides the character edit distance by the length of the human reference after normalization. The tools also measure word error rate, missing or thin workings, and final-answer agreement. The published OCR had an approximately **15% median content CER** on the gold transcripts. The project notes identify number lines and question text bleeding into the working region as persistent reading problems. That figure belongs to the published OCR stage. [OCR evaluation](src/evaluate_transcription.py) · [OCR results](ARCHITECTURE.md#1-transcription--srctranscribe_workingspy)

### Reasoning with a fixed output format

The diagnosis prompt provides the question, answer key, parsed working, code definitions, and up to six teacher-labelled workings for the same question where available. The reasoning run can also receive the original photo. For each row the model returns an answer-equivalence flag and an ordered list of up to three valid codes. The answer flag helps the system place `NONE`, while the root-code prediction uses the working to identify which mistake best explains the rest of the solution. [Diagnoser](src/diagnose_misconceptions.py)

The single-pass Qwen run gave us a cheap first signal. In the longer Qwen configuration, the first decoding pass had a **2,048-token reasoning budget**. The second pass closed the reasoning and primed the response with `ANSWER_CORRECT:`, so rows that used the whole budget still had a chance to emit a parseable diagnosis. DeepSeek R1-Distill-Qwen-32B brought useful disagreement to the published stack. Its standalone OOF MAP@3 was **0.579** versus **0.656** for the longer Qwen run, and their first picks agreed on only about **55%** of rows. The next submission with R1 reached **0.73883** public MAP@3. [Decoding implementation](src/diagnose_misconceptions.py#L69) · [Reasoner comparison](ARCHITECTURE.md#2-reasoners--srcdiagnose_misconceptionspy)

### What changed in the later runs

![LoRA-adapted OCR supplies new transcripts to Qwen and R1. The handwriting image also reaches image-enabled Gemma and the separate vlcls classifier. Each branch sends its predictions to the stack.](assets/writeup/02-ocr-and-image-classifier.png)

*Figure 2. Re-diagnosis reuses the OCR adapter’s text. The image classifier contributes a separate source of code scores.*

We regenerated diagnoses using a **LoRA-adapted OCR** run tagged `q9ocr`. This changed the evidence the downstream reasoners received. The later submission records identify the Qwen re-diagnosis as `q38ti2k_q9ocr`, R1 on LoRA-OCR as `r1q9`, and the image-enabled Gemma run as `g4q9`. Regenerating these predictions was an inference step. In standard LoRA, the pretrained weight matrix $W_0$ stays frozen while training learns two small matrices $A$ and $B$, giving $W = W_0 + (\alpha/r)BA$ at an adapted layer, where $r$ is the adapter rank. The exact OCR backbone, training data, hyperparameters, and post-adaptation CER are unavailable in the submission records. [LoRA paper](https://arxiv.org/abs/2106.09685)

We then added `vlcls`, a **direct image-classification source** that provided per-code predictions to the same stack. This gave the ranker a visual signal alongside the reasoners, retrieval, and statistical features. The notes record a 10-seed bagged variant and a seed-1 variant. The classifier backbone, head, auxiliary inputs, and fold training procedure are unavailable in the public snapshot. The published `finetune_classifier.py` covers the earlier LoRA text-classification experiment. [Published text classifier](src/finetune_classifier.py#L22)

| Later run tag | What the submission notes establish |
| --- | --- |
| `q38ti2k_q9ocr` | Longer Qwen diagnosis rerun with LoRA-OCR |
| `r1`, `r1q9` | R1 source and the later R1 rerun on LoRA-OCR |
| `g4q9` | Gemma diagnosis with images |
| `retr` | Semantic retrieval signal |
| `q38q9`, `g4fp8`, `ps27qi` | Additional named sources. Their exact checkpoints and prompts are absent from the public snapshot. |
| `fam1 trans0` | Flags recorded for those bagged stacks. Their definitions are absent from the public snapshot. |
| `vlcls` | Direct image classifier added as a stack source |

## Three cheaper signals that stayed useful

**Counts with hierarchical smoothing.** Some wrong methods recur for the same question. The prior starts from global code frequencies, then updates them using topic counts, then question counts. If $n_q(c)$ counts code $c$ on question $q$ and $n_q$ is the total number of labelled examples for $q$, the final step is

$$
p(c\mid q)=\frac{n_q(c)+\alpha_q\,p(c\mid t)}{n_q+\alpha_q}.
$$

The topic distribution uses the same calculation with the global distribution as its prior. The published stack uses pseudo-count strengths of $\alpha_q=8$ and $\alpha_t=30$. An unseen question falls back to its topic, then to the global distribution if the topic is also unseen. This lets a common question-specific mistake surface without treating a handful of examples as certainty. [Hierarchical prior](src/hierarchical_prior.py)

**Character patterns in the transcription.** The text baseline fits logistic regression to character TF–IDF features from the question and working. It uses 2–5-character n-grams and a separate feature for whether the parsed answer matches the key. Short character patterns preserve cues from numerals and operators. The output is a score per code in the shared label space. [TF–IDF classifier](src/tfidf_baseline.py#L22) · [Answer matching](src/answer_parsing.py)

**Votes from similar workings.** The retrieval branch embeds the topic, question, and working with multilingual E5-small. It finds nearby labelled examples by cosine similarity and gives more similar neighbours more of the vote. For query $i$, neighbour set $\mathcal N_i$, cosine similarity $s_{ij}$, and temperature $\tau$, the score for code $c$ is

$$
p_{\mathrm{retr}}(c\mid i)=
\frac{\sum_{j\in\mathcal N_i}\mathbf 1[y_j=c]\exp(s_{ij}/\tau)}
     {\sum_{j\in\mathcal N_i}\exp(s_{ij}/\tau)}.
$$

The public script defaults to 20 neighbours and $\tau=0.1$. For training rows it searches the training side of each fold. For test rows it searches all labelled data. Retrieval was modest alone at approximately **0.519 OOF**, yet in the reported comparison it raised stack OOF from **0.7168 to 0.7238** and public MAP@3 from **0.722 to 0.726**. A source can help the ranker by recovering cases that other sources miss. [Retrieval implementation](src/semantic_retrieval.py) · [Reported retrieval comparison](ARCHITECTURE.md#4-semantic-retrieval--srcsemantic_retrievalpy)

## How the LightGBM ranker learns to order codes

![A toy candidate table with reasoner, retrieval, and image scores flows into LightGBM and emits three ranked codes. Moving the correct code from third to first changes its MAP@3 credit from one third to one.](assets/writeup/03-candidate-ranker.png)

*Figure 3. A single working’s candidate group. The labels and scores in the diagram are illustrative.*

### One student working becomes a group of candidate rows

All sources use the same code list. A reasoner’s ordered predictions become scores by assigning weights $1, 1/2, 1/3$ to the first three positions and normalizing the result. These are rank-derived scores. The statistical sources already produce a distribution over codes. The public stack takes the top eight codes from each source and forms their union, with `NONE` always present. [Score conversion](src/blend_predictions.py#L18) · [Candidate construction](src/stack_ranker.py#L59)

For one working $i$ and a candidate $c$, one feature row contains each source’s score $p_s(i,c)$ and rank $r_s(i,c)$, the mean source score, best source rank, answer-check signals, and the code’s taxonomy category. The training label is $1$ for the teacher’s root code and $0$ for the other candidates. LightGBM sees all candidates for a working as a single group. If the correct code is absent from the pool, no ordering of that pool can recover it. The three-reasoner architecture reported roughly **96.8%** candidate coverage. [Features and group fitting](src/stack_ranker.py#L59) · [Reported candidate coverage](ARCHITECTURE.md#5-candidate-level-stack--srcstack_rankerpy)

### Why swaps near the top matter

The public model uses LightGBM’s **LambdaRank** objective with a truncation level of 3. A useful way to read the objective is to compare a relevant candidate $c^+$ with an irrelevant $c^-$. Given model scores $f^+$ and $f^-$, the logistic pair loss is $\log(1+\exp[-\sigma(f^+-f^-)])$. LambdaRank scales the pair’s gradient using the size of the NDCG change associated with swapping their positions. The pair receives more pressure when the positive code sits too low and the swap would substantially improve the top of the list. LightGBM’s implementation uses its own scaling and normalization. [Ranker settings](src/stack_ranker.py#L83) · [LightGBM LambdaRank parameters](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#lambdarank_truncation_level)

For binary relevance, a relevant item at position $r$ has a DCG discount of $1/\log_2(r+1)$. With one relevant code in the candidate group, ideal DCG is $1$. In the usual NDCG illustration, swapping it from third to first changes the discounted gain from $0.5$ to $1$. The corresponding competition score changes from $1/3$ to $1$. **We train with a ranking surrogate and evaluate with MAP@3.** At test time the model scores each candidate, sorts within the group, and writes the three highest-scoring codes. [Sorting and CSV export](src/stack_ranker.py#L132)

### OOF and bagging answer different questions

Out-of-fold predictions approximate what a source can do on a held-out example. In the public code, row-level stratified five-fold splits drive the prior, TF–IDF and retrieval predictions and the ranker evaluation. The split deliberately allows the same question across folds, matching the task’s question overlap. The ranker holds out all candidate rows for a given working together, then fits on all labelled candidate groups for submission. The earlier LLM prompts use same-question exemplars and exclude the current trace, so their exemplar selection is leave-one-out at row level. A fully nested evaluation would also restrict those exemplars and regenerate learned features inside each outer fold. [Folds](src/common.py#L26) · [Prompt exemplar selection](src/diagnose_misconceptions.py#L149) · [Ranker validation](src/stack_ranker.py#L116)

Seed bagging combines predictions from multiple seeded fits to reduce sensitivity to one fit. For example, a score-averaging bag would use $\bar f(i,c)=B^{-1}\sum_{b=1}^B f_b(i,c)$ before sorting. The example illustrates a common aggregation rule. The later submission notes record a **10-seed bag**, with its exact aggregation and seed settings unavailable in the public repository.

## What moved the leaderboard

![Selected public scores rose from 0.535 for the prior to 0.77550 for the ten-seed image stack. The seed-1 image stack scored 0.77333 public and reached the highest private score of 0.78456.](assets/writeup/04-score-progression.png)

*Figure 4. The 10-seed image stack led on the public split. The seed-1 variant led on the private split.*

| Experiment | OOF MAP@3 | Public MAP@3 | Private MAP@3 |
| --- | ---: | ---: | ---: |
| Hierarchical prior alone | — | 0.535 | — |
| Direct diagnosis + prior | — | 0.649 | — |
| Partial budgeted Qwen reasoning | — | 0.661 | — |
| Full budgeted Qwen reasoning | — | 0.714 | — |
| Weighted reasoning + direct diagnosis + prior | — | 0.717 | — |
| Candidate ranker | 0.7168 | 0.722 | — |
| Candidate ranker + multilingual retrieval | 0.7238 | 0.726 | — |
| Three-reasoner stack including R1 | 0.7309 | 0.73883 | — |
| Bagged LoRA-OCR re-diagnosis stack | 0.7664 | 0.76728 | — |
| Bagged stack with Gemma images and R1 on LoRA-OCR | 0.7736 | 0.76728 / 0.76566 † | — |
| Stack + `vlcls`, 10-seed bag | 0.7754 | **0.77550** | 0.78202 |
| Stack + `vlcls`, seed 1 | 0.7789 ‡ | 0.77333 | **0.78456** |

† The same description appears twice in the submission records alongside these two scores. The exact run-to-score mapping is unresolved. Another entry shows **0.76683 public / 0.77081 private** without an unambiguous configuration.

‡ The seed-1 run reports OOF on **3 of 5 folds**. Comparing its OOF directly with a full five-fold figure would require evaluating on the same validation rows.

The earlier experiments show where the gains came from in that version. Full reasoning coverage took the public score from **0.649** for the direct-diagnosis blend to **0.714** for budgeted reasoning. Candidate ranking, retrieval, and model diversity added further gains. An additional SEA-LION reasoner was tried and dropped after the reported stack OOF fell to about **0.726**. In the later runs the best public result came from the image-classifier stack with 10-seed bagging, and the best private result came from the image-classifier seed-1 variant. The later runs changed multiple settings, so their scores measure the full submissions. [Early progression and ablations](ARCHITECTURE.md#score-progression) · [Saved CSVs](submissions/)

Two other experiments helped diagnose limits. The public LoRA text classifier took the question, key, and parsed working and learned to predict the root code with cross-entropy. The run log in the stage list records **0.547 MAP@3 on fold 0**, after which we paused it. Separately, the ceiling analysis substituted the human transcript and gold answer-correct flag into the text and prior branches. That probe tested how much extra information perfect transcription or answer checking could give those specific models. Those gold fields were available for analysis on the labelled split. [Text-classifier trial](orchestration/pipeline_stages.txt#L14) · [Gold-input probes](src/ceiling_analysis.py)

## Where to start in the code

| To inspect | Open |
| --- | --- |
| Image-to-text prompt, formatting cleanup, OCR metrics | [OCR](src/transcribe_workings.py), [cleanup](src/clean_transcription.py), [evaluation](src/evaluate_transcription.py) |
| Reasoning prompt, taxonomy, and two-pass decoding | [Diagnoser](src/diagnose_misconceptions.py) |
| Hierarchical prior, sparse text features, nearest-neighbour voting | [Prior](src/hierarchical_prior.py), [TF–IDF](src/tfidf_baseline.py), [retrieval](src/semantic_retrieval.py) |
| Weighted blending, candidate features, model training, CSV output | [Blend](src/blend_predictions.py), [ranker](src/stack_ranker.py) |
| Resumable GPU stages and run dependencies | [Stage list](orchestration/pipeline_stages.txt), [supervisor](orchestration/pipeline_supervisor.sh), [setup notes](REPRODUCE.md) |

The source expects the competition data and images under `data/`, model weights under `models/`, and separate general Python and vLLM environments. The reconstructed pipeline provides runnable LoRA-OCR, image-classifier and bagged-stacking stages with documented defaults. Regenerating the exact historical CSVs would require their original checkpoints or prediction caches and run configurations. [Reconstruction guide](REPRODUCE.md)
