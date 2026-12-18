# Distillation: Claude's labels into small local models

**Question:** can a small local model, trained on Claude's news-sentiment labels, replace Claude as a
signal: does it agree with Claude, does it hold up on human labels, does its signal predict next-day
relative returns as well as Claude's, and what does serving it cost?

**Status:** code, tests and the Colab notebook are done. Results are **pending**: the teacher labels
have not been bought yet, and no student has been trained on real data. Every number below the
"Results" heading is filled in from `results/distill.json` by `scripts/10_distill_report.py`.

## Pipeline

| Step | Command | Where | Cost |
|---|---|---|---|
| Teacher labels on train | `python scripts/03_run_llm.py --variant teacher` (run `--estimate-only` first) | local (needs `data/`, API key) | teacher reserve only |
| Val teacher labels + Colab bundle | `python scripts/09_train_student.py prepare` | local | $0, reuses the cached zero-shot outputs |
| Untrained FinBERT predictions | `python scripts/09_train_student.py baseline` | local, CPU is fine | $0 |
| Train 3 students (+ ablation) | `notebooks/distill_colab.ipynb` (`09_train_student.py train --student all --weighting both`) | Colab / Kaggle T4 | free tier |
| Serving cost of the best student | `python scripts/11_distill_serving.py --run <run>` | local | $0 |
| Report | `python scripts/10_distill_report.py` | local | $0 |
| CPU smoke run (also in CI) | `python scripts/09_train_student.py smoke` | anywhere | $0 |

## Design decisions

### Teacher labels

- **Same teacher as the benchmark row:** the `teacher` variant of `03_run_llm.py` uses the zero-shot
  model, prompt version (`v2`), system prompt and JSON schema, through the same cache and spend ledger.
  The students learn exactly the labels whose downstream IC is in the README table.
- **Train split only, 1 article per stock-day, stratified by month x ticker:** 4,000 of the ~26,700
  train stock-days (2018-2021). Proportional allocation over (month, ticker) cells
  (`sampling.stratified_sample`) keeps every year and ticker represented; a plain random sample of a
  few thousand can leave months or names thin.
- **Budget:** the variant may spend only `llm.budget.reserve_teacher_usd` ($4.00), minus what earlier
  teacher runs already spent (`budget.run_limits`, ledger entries labelled `llm_teacher:`). Benchmark
  variants still cannot touch the reserve. At the zero-shot run's measured usage (1,048 input / 119
  output tokens per article, $0.82 per 1K via the Batch API), 4,000 articles are about $3.30; the
  `--estimate-only` count is the number to trust.
- **Dev set for early stopping:** the last 10% of train trading days, after a 5-trading-day embargo
  (`dataset.assign_distill_split`), mirroring the main purged split. Val is never used for training
  decisions.
- **Val teacher labels:** the existing Claude zero-shot outputs on val (status ok), i.e. the same 6,365
  articles as `07_same_subset_table.py`. No new API calls.
- **Never the test split:** every distillation file passes `check_no_test_dates` (no date after
  `split.val_end`, no `test`/`embargo` rows) when it is written and when it is read.

### Student inputs

- **Same masking as the teacher:** a student reads `student_text(title_masked, body_masked)`, which is
  the teacher's user message: company names, aliases and the ticker replaced by "the Company", lead cut
  to 600 characters. `03_run_llm.py` asserts, row by row, that the stored student text equals the
  message sent to Claude. Students therefore cannot learn ticker identity.
- **The Colab bundle has no identity:** `bundle.zip` holds masked text, Claude's direction and
  confidence, date and split. No tickers, no returns, no realised labels.
- **Serving:** the service only receives headlines, so a student is served with the headline in the
  same template and an empty lead (`"Headline: {headline}\n\nArticle lead: (not available)"`).

### Why these three students

| Student | Size | What it tests |
|---|---:|---|
| **A. FinBERT, continued fine-tuning** (`ProsusAI/finbert`) | 110M | Does Claude's label set add anything to a finance-sentiment model? It keeps FinBERT's trained 3-way head and its label order and is the same architecture as the served model, so it would be a drop-in replacement. |
| **B. DeBERTa-v3-small, full fine-tune** | 142M | A strong general encoder with no finance pretraining: is domain pretraining needed, or are the teacher labels enough? |
| **Main: Qwen2.5-0.5B + LoRA**, sequence-classification head | 503M (8.8M trainable, 1.75%) | A decoder LM, the closest in kind to the teacher, still small enough for CPU serving. |

**Why LoRA for Qwen:** full fine-tuning 0.5B parameters with AdamW needs fp32 weights, gradients and
two optimizer moments (about 8 GB before activations) and invites overfitting on ~3,600 labels. LoRA
(rank 16, alpha 32, dropout 0.05, on `q,k,v,o,gate,up,down` projections) trains 1.75% of the
parameters plus the new 3-way head (`score`, trained fully). After training the adapters are merged,
so the student is saved, served and exported like the other two.

### Training

- 3-class cross-entropy on Claude's direction; AdamW, linear warmup (10%) and decay, gradient clipping
  at 1.0, fp16 autocast on CUDA with **fp32 master weights** (transformers 5 otherwise loads
  DeBERTa-v3 in fp16 and Qwen2.5 in bf16 as stored, and AdamW on fp16 weights produced a NaN loss in
  one step).
- Early stopping on dev macro-F1 vs the teacher (patience 2); the best epoch's weights are restored.
- Hyperparameters are in `configs/config.yaml` (`distill.students`) and copied, with seed, versions,
  GPU, trainable parameter count, wall-clock time and the dev history, into
  `results/distill/train_<run>.json` together with the git commit and config (`t2a.provenance`).
- **Ablation, confidence as example weight** (`--weighting confidence`, runs suffixed `_confw`): each
  example's loss is weighted by Claude's confidence, so labels Claude was unsure about count less.
  This uses the confidence without inventing a probability for the classes Claude did not choose.

### Signal

`score = P(positive) - P(negative)`, the FinBERT service definition, averaged per stock-day and fed to
the shared evaluator like every other method.

## Evaluation (val only)

1. **Agreement with Claude** on the 6,365 val articles: accuracy, macro-F1, Cohen's kappa, and
   expected calibration error (top-label, 10 bins). The lexicon has no probabilities; its class is the
   sign of its score (0 = neutral), and it has no ECE.
2. **Human labels** (`t2a.distill.external`, pinned Hugging Face revisions):
   - **Financial PhraseBank, `Sentences_AllAgree`** (2,264 sentences, labels already
     negative/neutral/positive). **Caveat: ProsusAI/finbert was fine-tuned on PhraseBank**, so FinBERT
     and the FinBERT student are scored on sentences they have seen. Their PhraseBank numbers are
     inflated and are flagged † in the table.
   - **`zeroshot/twitter-financial-news-sentiment`**, validation split (2,388 tweets), which FinBERT
     was not trained on. Mapping from the dataset card: 0 Bearish -> negative, 1 Bullish -> positive,
     2 Neutral -> neutral. URLs are removed and cashtags (`$AAPL`) become "the Company"; company names
     in the text cannot be masked without a tagged ticker and are left as they are.
   - Students read each sentence in the training template (headline slot, no lead); FinBERT reads
     the plain sentence.
3. **Downstream signal:** each student through the shared evaluator on exactly the
   `07_same_subset_table.py` articles, next to Claude, FinBERT and the lexicon: IC, t-stat, IC hit rate,
   gross and net Sharpe. Differences to Claude (and to FinBERT) get 95% confidence intervals from a
   paired circular block bootstrap over days (2,000 resamples, 5-day blocks): both methods are resampled
   on the same days, which removes the day-to-day noise they share.
4. **Serving cost:** the best student is exported to ONNX like the served FinBERT (fp32 reference,
   then fp16-stored weights with fp32 compute), checked for parity with PyTorch, and benchmarked with
   `service/scripts/bench_latency.py` through the same service code as FinBERT, on the same CPU with 1
   thread (the Cloud Run setting). Dollars per 1K articles = batch-32 CPU time x Cloud Run list price
   (1 vCPU plus the memory size that fits the measured peak memory), against Claude's measured $0.82 per
   1K via the Batch API.

## Results

**Pending.** Filled from `results/distill.md` once the steps above have run.

### Checks already run (no real teacher labels involved)

- All three pinned students load, train two steps on CPU and predict (transformers 5.24.1, torch 2.16).
- Qwen2.5-0.5B + LoRA (r 16, 7 target modules): 8,800,896 trainable of 502,836,352 parameters (1.75%).
- ONNX export and parity with PyTorch (two-step weights, 100 fixture headlines through the service's
  code path): max |prob diff| 9e-8 (DeBERTa fp32), 8e-7 (Qwen fp32), 1.6e-4 / 3.5e-4 with fp16-stored
  weights, 100% argmax agreement. Files: DeBERTa 284 MB, Qwen 989 MB (fp16-stored).
- Preview latency on a cloud dev container (Intel Xeon @ 2.10GHz, 1 thread, 20 requests, 2-step weights:
  latency depends on the architecture, not the weights). Not the final measurement:

  | Model | p50 / p95, 1 headline | p50, 32 headlines | Peak memory | $ per 1K (Cloud Run list) |
  |---|---:|---:|---:|---:|
  | FinBERT (served) | 69 / 107 ms | 1,086 ms | 0.77 GB (1 GiB) | ~$0.0009 |
  | Qwen2.5-0.5B student | 303 / 388 ms | 6,335 ms | 3.05 GB (4 GiB) | ~$0.0067 |
  | Claude zero-shot (Batch API) | 1,888 / 2,464 ms (sync call) | | | $0.82 |

## Limitations

- **Claude's labels are not ground truth.** Matching Claude is only worth something if Claude's
  signal is: its val IC (0.027, t 1.93) is within about one standard error of FinBERT's and the
  lexicon's, and no method survives 5 bps costs.
- **4,000 teacher labels** is what the $4 reserve buys; a student may be data-limited.
- **One validation year (2022).** The test split is still untouched (separate roadmap item).
- **Input difference:** students read headline + lead; the benchmarked FinBERT reads the headline only.
  A student that beats FinBERT downstream may be using the lead, not the teacher's labels.
- **Claude is not scored on the human-labeled sets:** that would cost about $3.80 more (4,652 sentences)
  and is not in the budget.
- **Latency is CPU-specific** and comparable only within one run of `11_distill_serving.py`.
- **Cloud Run cost** ignores the free tier, idle time and cold starts, and the per-request charge was
  not confirmed on the pricing page (it is under $0.0001 per 1K articles either way).
