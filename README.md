# ML Workflows

Prefect 3 workflows for Sefaria's ML embedding pipeline. Runs on a self-hosted Prefect server with a Kubernetes work pool.

## Flows

### `create-dataset`
Pulls a raw data file from GCS, normalizes/chunks it, and writes the resulting dataset back to GCS.

### `train-embeddings`
Pulls the normalized dataset from GCS and fine-tunes a sentence embedding model. Runs on a GPU node.

### ModernBERT pretraining (`encoder-pretraining` tag)
Continues masked-language-model pretraining of ModernBERT on Sefaria's English corpus so the result can be fine-tuned for NER and other tasks. Run in this order (`extend-tokenizer` is optional):

| Flow | Runs on | What it does |
|---|---|---|
| `extend-tokenizer` | CPU | Adds Hebrew tokens to ModernBERT's tokenizer: vowel marks are stripped by the normalizer, and BPE merges are learned on the training split and prepended, so English tokenization is unchanged. Refuses to publish if special-token ids move or English tokenization changes. Writes `new_token_init.json` so new embeddings start as the mean of their old subtokens |
| `prepare-mlm-corpus` | CPU | Tokenizes the training JSONL (with the base or an extended tokenizer), drops documents that share a 10-word span with the NER gold set, packs 1024-token windows, writes `.npy` shards and a `manifest.json` to GCS, and reports how badly the tokenizer fragments inline Hebrew |
| `pretrain-modernbert` | A100 | Trains with the Hugging Face `Trainer`, saves a checkpoint to GCS every 10 minutes, resumes from the newest checkpoint on start, and writes the final model and a report |
| `pretrain-supervisor` | CPU | Calls `pretrain-modernbert` and starts it again when the run ends `Crashed` (spot eviction or unschedulable pod); optionally moves to on-demand A100s after repeated crashes |
| `evaluate-mlm` | A100 | Compares masked-token loss and accuracy of the pretrained model with base ModernBERT, per source, and prints fill-mask samples (base comparison is skipped when the vocabulary was extended) |
| `evaluate-ner-probe` | A100 | Fine-tunes each model on the `Sefaria/en_linker_gold_dataset` Person/Citation set with identical cross-validation splits and compares word-level span F1 against the first (baseline) model |

Start a run from the Prefect UI by running `pretrain-supervisor`. Use `gpu_parameters` to override training settings, for example `{"learning_rate": 0.0003, "max_tokens": 30000000}` for a learning-rate sweep run. Re-running with the same `run_name` resumes from that run's checkpoints, and a finished run is skipped.

GCS layout (bucket `sefaria-ml-models`):

```
modernbert/corpus/<data-version>/        # shards + manifest.json from prepare-mlm-corpus
modernbert/runs/<run_name>/checkpoints/  # last two checkpoints and latest.json
modernbert/runs/<run_name>/final/        # final model, written with a _SUCCESS marker last
modernbert/runs/<run_name>/training_report.json
```

The model is trained on web pages and library texts with mixed licenses and is for internal use only.

### Roshei tevot expansion (`roshei-tevot` tag)

Trains BEREL 3.0 (`dicta-il/BEREL_3.0`; runs before Nov 20, 2026 used `dicta-il/BEREL`, version 1.0) to pick the expansion of a roshei tevot abbreviation in context. The main model is siamese (context and expansion embedded separately, expansions precomputed); a cross-encoder trained on the same data measures how much accuracy that design gives up. Data is `Sefaria/berel-roshei-tevot` (private). The pods have no Hugging Face token, so the flows read a copy under `gs://sefaria-ml-models/roshei-tevot/data/` (one dated folder per dataset build, `berel-roshei-tevot-YYYY-MM-DD/`; the undated folder is the Nov 5 build; `dataset_repo` accepts either an HF dataset id or a `gs://` prefix; re-copy after the dataset changes). The dataset also holds `lexicon/surface_index.jsonl` (abbreviation to expansions, with library frequency) and `metadata/hebrew_titles.json` (English to Hebrew titles and categories, from the Sefaria table of contents). The lexicon, letter checker and spelling folds come from the `expand_roshei_tevot` experiment in `Sefaria/translation-engine`; the code is vendored in `app/roshei_tevot/steps/vendor/` (pinned commit in each file header; re-sync rather than edit).

| Flow | Runs on | What it does |
|---|---|---|
| `train-roshei-tevot` | A100 | `architecture: siamese` or `cross`. Hugging Face `Trainer` with GCS checkpoints every 10 minutes and resume on start, like `pretrain-modernbert`; run it through `pretrain-supervisor` with `deployment_name: train-roshei-tevot-flow/train-roshei-tevot` to restart after spot evictions. Logs validation top-1 at every evaluation |
| `build-expansion-index` | A100 | Embeds all ~57k lexicon expansions with a trained siamese model and writes `embeddings.npy` (fp16, under 100 MB) and `lexicon.json` to GCS. Load with `ExpansionIndex.load` and keep it in RAM |
| `evaluate-roshei-tevot` | A100 | Ranks each row's candidates on `val`, `test_seen_keys` and `test_unseen_keys` for each model, sweeps the frequency prior, picks it on val, and checks the success criterion. `gap_to_first` compares every model with the first one listed. Any other `<name>.jsonl` in the dataset folder (same row format, with the dataset's candidate fields) can be listed in `splits`; λ is still picked on `val` when `val` is listed, else on the first split |
| `filter-easy-roshei-tevot` | A100 | Scores every train row a trained model would train on (same candidate attachment as training) and writes a copy of the dataset whose `train.jsonl` leaves out `drop_fraction` of the rows it gets right with a margin of at least `margin` (gold minus best other candidate, in model units), never taking a (key, sense) below `min_rows_per_sense` and never dropping `keep_sources`. Other files are copied unchanged; `filter_report.json` (margin histogram, easy counts at other margins, drops by source and kind) and `filter/scores.jsonl.gz` are added. About 600k rows; bf16, batch 512 |

**Candidates are sense classes.** `candidate_source: dataset` (default) ranks the lexicon's sense classes for the key, not individual readings. The dataset builder writes each key's train-only readings (`candidates`, at most 10, with `candidate_train_counts` and `candidate_senses`); readings in one class (spelling and inflection variants, איכא דאמרי / אית דאמרין) become one candidate whose text is the class's most-trained reading and whose frequency is the class's summed train count. The target is the label's `sense`, so a variant of the right sense is never a negative and any reading of it counts as right; a label with no sense class (about 6%) is matched to a reading by the spelling folds. No held-out label or count reaches a candidate list, its order or the frequency prior. Rows whose key has fewer than two classes are left out of training and ranking metrics (`min_candidates`); the candidate report counts how many of those are right by default (`dropped_and_right_by_default`), so accuracy over all rows can be stated. `test_unseen_keys` has no train-only list (the dataset scores it as generation); its rows fall back to `independent_candidates` (kizur, seed, gematria, corpus-supported edition tables), which cover only a few hundred rows. `candidate_source: lexicon` is the older reading-level lookup in `lexicon/surface_index.jsonl` with the letter check; that index counts every labelled example, held-out ones included, so its scores are optimistic.

**Input.** Siamese query: `[CLS] {Hebrew category} | {Hebrew title} [SEP] …before <abbr> {surface} </abbr> after… [SEP]`, pooled over the marked span. Siamese candidate: `[CLS] {expansion} [SEP]`, mean pooled. Cross-encoder: `[CLS] {expansion} [SEP] {category} | {title} [SEP] …context… [SEP]`, scored from CLS plus the marked span. Up to 200 words per side within 512 tokens (BEREL's position limit), trimmed symmetrically around the marked token. On a 24 GB L4, set `gradient_checkpointing: true` to keep batch 128 (about 30% slower); run it with `job_variables: {node_selector: {sefaria-pool: l4-ondemand}}` (on-demand, so no supervisor needed). `<abbr>` and `</abbr>` are added tokens (BEREL has no unused slots).

**Loss.** Siamese: InfoNCE over the batch pool (targets plus up to 7 mined negatives per row, deduplicated by folded spelling), plus `within_weight` times cross-entropy over each row's own candidates. Cross-encoder: cross-entropy over each row's target and up to 7 mined negatives. Rows are resampled with weight `1 / count(key)^0.5`, times `(share of the row's sense within its key)^-sense_beta` (default 0.5, capped at `sense_max_boost` = 10) so rare senses of common keys are seen more; synthetic swapped-back rows count half; gold and LLM labels count the same.

**Scoring.** `score = model score + λ · log(1 + frequency)` (the train count with `candidate_source: dataset`), with λ swept over `prior_weights` and chosen on val by `balanced_top1`, the mean top-1 over the majority, common and rare sense bands (`scores_blob` also writes every model's raw candidate scores, one JSON line per row, for combining models offline; `prior_select: balanced`, the default; `top1` picks on overall top-1, which is dominated by majority senses and favoured a strong prior that cost rare senses about 5 points on Nov 20, 2026). Success means top-1 at least 3 points above the most-frequent-expansion baseline on `val` and `test_seen_keys`. Reports break each split down by `source` (gold, llm, recheck), `kind` (abbreviation, truncation), category, and `by_sense_share`: how common the label's sense is within its key in train (majority, common at 10%+, rare under 10%, unseen in train). At inference, `decide(ranked, min_score, min_margin)` abstains when the answer is weak or too close to the runner-up.

### Hebrew error detection (`error-detection` tag)

Fine-tunes BEREL 3.0 (`dicta-il/BEREL_3.0`; do not use `dicta-il/BEREL`, which is version 1.0) as a binary token classifier that marks the words of a Hebrew or Aramaic passage that are errors: OCR damage, typos, broken spacing, stray characters. Its flagged-word rate per version is meant to become a version-quality score. Data is `Sefaria/hebrew-text-corrections` (private): windows of text from Sefaria's edit history where an editor later fixed an error, plus synthetic windows with injected errors. It is built by the `version_quality_from_history` experiment in `Sefaria/translation-engine`, which also holds the plan (`TRAINING_PLAN.md`). The pods have no Hugging Face token, so the flows read a copy at `gs://sefaria-ml-models/error-detection/data/hebrew-text-corrections/` (re-copy after the dataset changes). The text normalization is vendored in `app/error_detection/steps/vendor/` (pinned commit in the file header).

| Flow | Runs on | What it does |
|---|---|---|
| `train-error-detector` | A100 | Hugging Face `Trainer` with GCS checkpoints every 10 minutes and resume on start; run it through `pretrain-supervisor` with `deployment_name: train-error-detector-flow/train-error-detector`. Weighted cross-entropy (`pos_weight`) for the error class; keeps the weights with the best validation PR-AUC |
| `evaluate-error-detector` | A100 | Word-level precision, recall, F1 and PR-AUC on the real validation and test splits (threshold chosen on validation), recall by fix kind, the lexicon and BEREL masked-LM baselines, and 100 flagged words labelled ok for a hand audit |
| `score-versions` | A100 | Runs a trained model over a fixed random sample of each version's segments (`gs://sefaria-ml-models/error-detection/data/version-sample/segments.jsonl`, about 300 segments per version with 20k+ words, built by `sample_versions.py` in translation-engine, since the pods cannot reach Sefaria's database) and writes `versions.csv` and `books.csv` (flagged words per 1,000 with 95% bootstrap intervals over segments) and `examples.json` (top flagged words per version) to `output_prefix` |
| `score-rows` | A100 | Writes every word of a dataset split (or of one held-out training fold) that a trained model scores at `min_score` or above, as JSONL, for LLM judging of uncorrected errors. With `n_folds`/`fold`, use a model trained with the same `n_folds`/`fold` (cross-fitting). Judged verdicts go back into the data as each row's `judged` field: 1 makes the word an error, -1 leaves it out of loss and metrics |

**Input.** Each dataset token is normalized (tags and niqqud removed, maqaf split), words that normalize to nothing are dropped, and whole words are packed into chunks of at most 256 word pieces. The first piece of a word carries its label. Label 2 (word missing) is mapped to 0.

**Training mix.** Real erroneous windows; their corrected copies with every word labelled ok (`paired_negatives`, weight `negative_weight`), so the model does not learn that every window has an error; synthetic windows at `synthetic_weight`. Validation uses real windows and their corrected copies only, never synthetic text.

GCS layout (bucket `sefaria-ml-models`):

```
error-detection/data/hebrew-text-corrections/   # dataset mirror
error-detection/runs/<run_name>/checkpoints/    # last two checkpoints and latest.json
error-detection/runs/<run_name>/final/          # final model and error_detection_config.json (validation threshold), _SUCCESS last
error-detection/runs/<run_name>/training_report.json
error-detection/eval/report.json
error-detection/data/version-sample/segments.jsonl    # segment sample for score-versions
error-detection/version-scores/<run_name>/           # versions.csv, books.csv, examples.json, meta.json
```

### Allusion classification (`allusion-detection` tag)

Fine-tunes BEREL 3.0 (`dicta-il/BEREL_3.0`) as a 6-way classifier that judges a candidate literary-allusion match
between a classical Hebrew commentary passage (the "citing" text) and a Tanakh verse (the "source" text): `genuine`,
`plausible`, `ambiguous-parallel-passage`, `false-regnal-formula`, `false-lexical-prooftext`, `false-other`. The
labels come from Claude Sonnet verdicts over the gap-tolerant lemma-overlap scanner's candidates, built by the
`text_matching` experiment in `Sefaria/translation-engine` (see `verify_full_unfiltered.py`); the final
train/val/test split and its `dataset_card.md` are built by the `allusion_classifier` experiment in the same repo.
The pods have no Hugging Face token, so the flows read the dataset at
`gs://sefaria-ml-models/allusion-detection/data/classifier/` (`train.jsonl`, `val.jsonl`, `test.jsonl`,
`label_map.json`, `dataset_card.md` — re-upload after the dataset changes). This is unrelated to the Shoshan
lemmatizer flows above (`lemmatize-corpus` etc.), which stage data under the same `allusion-detection/` bucket
prefix for a different, earlier step of the same project.

| Flow | Runs on | What it does |
|---|---|---|
| `train-allusion-classifier` | A100 | Hugging Face `Trainer` with GCS checkpoints every 10 minutes and resume on start; run it through `pretrain-supervisor` with `deployment_name: train-allusion-classifier-flow/train-allusion-classifier`. Class-weighted cross-entropy (sqrt-inverse-frequency, computed from the train split's own label counts — see the dataset card, ~96% of examples are `false-other`); evaluates every epoch and reports macro-F1 plus per-class F1 to Slack; keeps the weights with the best validation macro-F1, never raw accuracy |
| `evaluate-allusion-classifier` | A100 | Macro-F1, per-class precision/recall/F1, a confusion matrix, and up to 200 misclassified test-split examples (with Sefaria ref provenance) for a hand audit |

**Input.** Cross-encoder pair: `[CLS] {citing paragraph, matched span wrapped in <mention>...</mention>} [SEP] {source verse, matched span wrapped the same way} [SEP]`, each side trimmed to ~200 words within BEREL's 512-token position limit. `<mention>`/`</mention>` are added as new special tokens (BEREL has no unused vocab slots, same as `roshei_tevot`'s `<abbr>`/`</abbr>`); their embeddings start at the mean of the quote/apostrophe embeddings, not at random.

**Why class-weighted loss, not a weighted sampler.** The rarest class has 4-11 training examples against ~5,200 `false-other`; the dataset card recommends (and the training code uses) sqrt-inverse-frequency loss weights rather than plain inverse, which would push weight ratios past 1000x and destabilize training for a payoff plain accuracy can't even see.

**Optimizer.** Plain AdamW (HF `Trainer`'s default), not IVON (a variational/Bayesian optimizer considered for the per-prediction-uncertainty triage use case): IVON needs real training-loop surgery (per-step weight sampling) and has no demonstrated `Trainer`/GCS-checkpoint-resume compatibility, so it's deferred to a later comparison run against this AdamW baseline rather than used here.

GCS layout (bucket `sefaria-ml-models`):

```
allusion-detection/data/classifier/                        # train/val/test.jsonl, label_map.json, dataset_card.md
allusion-detection/classifier/runs/<run_name>/checkpoints/  # last two checkpoints and latest.json
allusion-detection/classifier/runs/<run_name>/final/        # final model and allusion_classifier_config.json, _SUCCESS last
allusion-detection/classifier/runs/<run_name>/training_report.json
allusion-detection/classifier/eval/report.json
```

## Repository structure

```
app/
  embeddings/
    flows/
      create_dataset.py     # create-dataset flow
      train_embeddings.py   # train-embeddings flow
  encoder_pretraining/
    flows/
      prepare_mlm_corpus.py     # prepare-mlm-corpus flow
      pretrain_modernbert.py    # pretrain-modernbert flow (GPU)
      pretrain_supervisor.py    # pretrain-supervisor flow (restarts after preemption)
      evaluate_mlm.py           # evaluate-mlm flow
    steps/
      data/                     # tokenizing, packing, masking, shard dataset
      training/                 # Trainer pipeline, GCS checkpoint callback, model loading
      evaluation/               # masked-token metrics, fill-mask samples
  utils/
    gcs.py                  # shared GCS helpers
chart/                      # Helm chart for the Prefect Kubernetes worker
Dockerfile                  # pytorch/cuda base image shared by both flows
Dockerfile.gpu-train        # newer torch + flash-attn for ModernBERT pretraining
prefect.yaml                # Prefect deployment definitions
requirements.txt
```

## Infrastructure

Both flows use the `sefaria-k8s` Kubernetes work pool. The GPU flow adds a `nvidia.com/gpu` toleration and resource limit so it's scheduled on a GPU node.

The Prefect worker runs in the `ml-infra` namespace. Flow jobs are also created in `ml-infra` via `job_variables.namespace`.

### A100 spot node pool for ModernBERT pretraining

The ML cluster is `cluster-1` (`us-east1-b`) in the `development-205018` project. `pretrain-modernbert` and `evaluate-mlm` select nodes with the labels `cloud.google.com/gke-accelerator: nvidia-tesla-a100` and `cloud.google.com/gke-provisioning: spot`. The existing `gpu-containernodepool` has P100s, so the selector keeps jobs off it. Create the pool once (A100 40GB is only offered in `us-east1-b`):

```bash
gcloud container node-pools create a100-spot \
  --project development-205018 --cluster cluster-1 --zone us-east1-b \
  --machine-type a2-highgpu-1g --spot \
  --accelerator type=nvidia-tesla-a100,count=1,gpu-driver-version=latest \
  --enable-autoscaling --min-nodes 0 --max-nodes 1 \
  --disk-size 200 --disk-type pd-ssd \
  --node-taints nvidia.com/gpu=present:NoSchedule,sefaria-pool=a100:NoSchedule
```

**The pool is tainted `sefaria-pool=a100:NoSchedule`, so nothing lands on an A100 unless it asks to.** Every GPU pod tolerates GKE's own `nvidia.com/gpu` taint, so without the second taint any GPU workload (for example a cauldron's NER server) can be scheduled onto the A100 and hold it indefinitely, blocking these flows. Every deployment in `prefect.yaml` that selects an A100 carries the matching toleration; a new A100 deployment needs it too. To add the taint to an existing pool (`--node-taints` replaces the whole list, so keep the GPU taint):

```bash
gcloud container node-pools update a100-spot \
  --project development-205018 --cluster cluster-1 --zone us-east1-b \
  --node-taints nvidia.com/gpu=present:NoSchedule,sefaria-pool=a100:NoSchedule
```

Quota in `development-205018` / `us-east1`: `PREEMPTIBLE_NVIDIA_A100_GPUS` is 1 (one spot A100 at a time, so no parallel sweep runs) and `NVIDIA_A100_GPUS` (on-demand) is 0. The supervisor's on-demand fallback is therefore off (`allow_on_demand: false`). To enable it, request on-demand A100 quota, create an `a100-ondemand` pool the same way without `--spot`, and set `allow_on_demand: true`.

The work pool's base job template is not deployed by CI. After changing `prefect_work_pools/sefaria-k8s-base-job-template.json` (this change adds a `node_selector` variable), update the `sefaria-k8s` pool with it before deploying.

The `ml-workflows-runner` Kubernetes service account maps to `ml-workflows-sa@development-205018.iam.gserviceaccount.com`. That account needs read and write access to the `sefaria-ml-models` bucket, which it does not have by default:

```bash
gcloud storage buckets add-iam-policy-binding gs://sefaria-ml-models \
  --member serviceAccount:ml-workflows-sa@development-205018.iam.gserviceaccount.com \
  --role roles/storage.objectAdmin
```

## Docker image

A single image is used for the embedding flows, based on `pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`. The ModernBERT GPU flows use a second image, `Dockerfile.gpu-train`, based on torch 2.6 (the minimum transformers 4.57 needs to resume a Trainer checkpoint) with a prebuilt flash-attn wheel. Both are built and pushed to Google Artifact Registry on every merge to `main`.

Image paths: `us-east1-docker.pkg.dev/<DEV_GKE_PROJECT>/containers/mlworkflows` and `.../containers/mlworkflows-gpu-train`

## GitHub Actions

| Workflow | Trigger | What it does |
|---|---|---|
| `build.yaml` | Push to `main` | Builds and pushes both Docker images, then deploys flows |
| `deploy-flows.yaml` | Manual or called by `build.yaml` | Runs `prefect deploy --all` |

### Required secrets

| Secret | Description |
|---|---|
| `DEV_GKE_PROJECT_ID` | Numeric GCP project ID (for Workload Identity) |
| `DEV_GKE_PROJECT` | GCP project name (for image registry path) |
| `DEV_GKE_SA` | GCP service account for Workload Identity auth |
| `PREFECT_API_URL` | URL of the self-hosted Prefect server API |
| `PREFECT_API_AUTH_STRING` | `user:password` for the Prefect server's basic auth (same value as `PREFECT_SERVER_API_AUTH_STRING` on the server in Coolify, and the `prefect-api-auth` secret in `ml-infra`) |

## Deploying the worker

```bash
helm upgrade --install prefect-worker chart/ --namespace ml-infra
kubectl rollout restart deployment/dev-prefect-worker -n ml-infra
```

## Local development

Copy `.env.example` to `.env` and fill in values, then run flows directly:

```bash
pip install -r requirements.txt
python -c "from app.embeddings.flows.create_dataset import create_dataset_flow; create_dataset_flow(...)"
```
