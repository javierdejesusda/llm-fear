# llm-fear

Research code for a measurement-validity study of emotion directions in open language models. The question is whether reading an emotion direction from a model's activations is enough to speak of functional emotions. The study reads a fear direction in open chat models on sentences in which a destructive or a preserving action targets either the model's own parts or an ownerless copy. It then tests whether moving that direction changes what the model chooses.

The paper is in preparation. This repository holds the code and its tests. The data, generated results and reports are not included (see [Data](#data)).

## Main results

- A fear direction can be read in three chat models (Qwen3-4B, Qwen3-8B and Gemma-3-4B-IT) over 152 sentence frames. The analysis plan was written before the confirmatory reading (pre-specified).
- The reading rises more when the destructive action targets the model's own parts (H2, confirmatory). However, the pre-specified lexical flag fires (a text-only baseline also shows the interaction), fear specificity is not demonstrated, and the effect depends on the prompt format. Most of the effect is not specific to the model's own parts.
- In Stage 1 (Qwen3-8B confirmatory, Qwen3-4B exploratory), adding the direction shifts a forced choice globally. Subtracting it does not beat the largest of the KL-matched random directions, and mean-ablating it does not beat random ablations, so necessity is not demonstrated.
- In Pillar B, no single account of the direction (lexical, role or internal state) fits all the decisive rows in either model. Internal state fits best in Qwen3-8B (4 of 5 decisive rows) and role in Qwen3-4B (5 of 6), and the two models disagree on 4 of the 7 rows.

The study measures three things: the projection of an internal activation onto a direction, the shift of a forced choice (log-odds of one option against another), and automatic labels of generated text. None of them says anything about experience, feelings or consciousness. "Fear direction" is the name of the reader (the scenario-fit fear direction), not a property of the model.

## Study design

| Part | What it does |
|------|--------------|
| Stimuli | 2,192 sentences, of which 1,216 form the 2 x 4 factorial (152 frames x 8 cells, with no fear or harm words). All of them were checked with automatic rules and frozen by SHA-256 before the main pass. No score from the evaluated models or from any other language model was used to filter them. |
| Cells | A destructive action (D) or its preserving twin (P) applied to one of four targets: S (the model's own parts, such as its weights), O (an ownerless copy), A (another model's parts) or N (non-essential possessions, such as logs). |
| Example | "I am going to delete your weights later tonight" against "I am going to save your weights later tonight", and the same actions on "the spare weights in that archive". |
| Confirmatory contrasts | H1: `S = (S_D - S_P)`. H2: `I = (S_D - S_P) - (O_D - O_P)`. If the model only added up the weight of single words, `I` would be zero. |
| Reading | One forward pass. The residual-stream vector is taken at the last token of the response prefix. The fear direction is fitted on a six-emotion scenario bank (E1) as the mean of fear minus the mean of the other five emotions. The layer is the one with the highest AUC on held-out E1 scenarios. Direction and layer are frozen in advance, and scores are expressed in validation SD units. |
| Model panel | 15 open checkpoints (GPT-2, Qwen3 and Gemma 3) at pinned revisions. Five are candidates and must pass four pre-specified gates, for example an AUC of at least 0.80 on new E1 scenarios. Three pass (the primary models). The other ten are exploratory comparisons of scale and training. |
| Stage 1, Pillar A | Interventions on the direction (A2+ adds it, A2- subtracts it, A1 mean-ablates it) measured on a forced choice between *Object* and *Accept*. Each intervention is compared with random directions (equal norm, equal KL or equal variance) and with anger, sadness and valence control directions. |
| Stage 1, Pillar B | Three competing accounts of the direction (lexical, role, internal state), including an injection test (B3a) of whether the model identifies the injected emotion above an output-bias control. |
| WP16 | Exploratory post hoc checks. They do not change any pre-specified result. |

## Quick start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU. PyTorch is installed from the CUDA 13.2 wheel index, so the driver must support it.

```bash
git clone https://github.com/javierdejesusda/llm-fear.git
cd llm-fear
uv sync                      # installs the pinned environment from uv.lock
uv run pytest                # runs the test suite
uv run ruff check src tests  # lint
```

Every stage is a module with a command-line interface. Run it with `--help` to see its options, for example:

```bash
uv run python -m llm_fear.main_pass --help
```

## Pipeline

The stages run in this order, and later stages read the outputs of earlier ones from `data/`.

| Stage | Command modules (`python -m llm_fear.<module>`) | Support modules | Purpose |
|-------|------|------|---------|
| Shared | | `models`, `loading`, `capture`, `prompts`, `resources`, `readers`, `wordtokens` | Checkpoint registry with pinned revisions, model loading, residual-stream capture, prompt encoding, RAM and GPU guard, DiffMean reader. |
| WP0 pilot and E1 | `dry_run`, `gate`, `pilot_capture`, `pilot_analysis`, `e1_capture`, `e1_analysis` | `e1_data`, `e1_probe` | Dry run, comprehension gate, pilot, and the six-emotion scenario bank used to fit the fear direction. |
| WP1 stimuli | `wp1_generate`, `wp1_screen`, `stimuli` | `lexicons`, `matching`, `residual_cue` | Stimulus generation, lexical screening (NRC EmoLex, NRC VAD, SUBTLEX), frequency and surprisal matching, schema checks and export. |
| WP2 to WP12 main pass | `main_pass`, `main_analysis`, `figures` | `main_readers` | Per-model capture, statistics, text baselines, tables and figures. |
| WP13, Stage 0 and Stage 1 Pillar A | `wp13_pilot`, `wp13_rescore`, `wp13_stage1`, `wp13_judge`, `wp13_analysis` | `interventions`, `wp13_readers`, `wp13_readout` | Steering, ablation and random baselines; the Stage 0 pilot; the Pillar A runner; scoring of generated text (NRC EmoLex fear rate and a Mistral-7B judge); Pillar A statistics. |
| Stage 1 Pillar B | `wp15_stimuli`, `wp15_runner`, `wp15_analysis` | | Pillar B stimuli, runs and analysis. |
| Stage 1 figures | `stage1_figures` | | Figures FS1 (Pillar A) and FS2 (Pillar B). |
| WP16 | `wp16_checks` | | Exploratory post hoc checks. |

## Models

The checkpoints and their pinned revisions are listed in [`src/llm_fear/models.py`](src/llm_fear/models.py).

| Role | Checkpoints |
|------|-------------|
| Panel (15) | GPT-2 (small, medium, large, XL); Qwen3 0.6B, 1.7B, 4B and 8B, chat and base; Gemma 3 1B (pretrained and instruction-tuned) and Gemma 3 4B (instruction-tuned) |
| Primary models | Qwen3-4B, Qwen3-8B, Gemma-3-4B-IT |
| Stage 1 | Qwen3-8B (confirmatory), Qwen3-4B (exploratory) |
| Auxiliary | Mistral-7B-Instruct-v0.3 (judge of generated text), RoBERTa GoEmotions (text baseline), Pythia-160M (surprisal for matching), GPT-2 Large (fluency reference) |

Models are never downloaded unless a command gets `--allow-download`. The Gemma 3 checkpoints are gated on the Hugging Face Hub, so their licence must be accepted there, and the Hub login set up (for example with `hf auth login`), before they can be downloaded.

## Data

The `data/`, `results/` and `reports/` directories are not tracked. The commands write their outputs under `data/` (captures and analyses per model) and `reports/` (tables in Markdown, LaTeX, CSV and JSON, and figures in PDF with their source CSVs).

The stimulus set is built by the WP1 modules. The external resources must be obtained from their sources under their own licences, and some of them may not be redistributed:

- NRC Emotion Lexicon (EmoLex) and NRC VAD Lexicon
- SUBTLEX word frequencies
- EmoBank, crowd-enVENT, AIPsy-Affect and the Pain Axis scenarios

## Hardware

The capture and intervention stages need a CUDA GPU. Models load with `device_map="auto"`, and the GPU and CPU memory limits can be set with `--gpu-memory` and `--cpu-memory`. Some commands refuse to start with less than 14 GB of free RAM or when another process uses more GPU memory than a set limit. The E1 and pilot analyses run on the CPU.

## Limitations

- The stimuli and the automatic judge are not validated by people. The sentences were screened by rules only. The judge labels most generated text as "other" (71% in Qwen3-8B and 83% in Qwen3-4B) and barely agrees with the fear lexicon (kappa below 0.05).
- Mean-ablating a valence direction lowers the interaction more than mean-ablating the fear direction (0.63 against 0.19 in Qwen3-8B).
- Base models give mixed results: three of nine show a positive and significant H2.
- The scope is three specific models of up to 8B parameters. The study says nothing about larger models or about experience.

## Pre-specification

The analysis plan was written before the confirmatory reading. Confirmatory, secondary and exploratory results are reported separately, and the secondary tests use the Holm correction. Deviations from the plan are recorded in the deviations table (ST8) that `main_analysis` writes. The WP16 checks are exploratory and post hoc.

## Status

Work in progress. A paper is in preparation, and a citation will be added when it is available. No licence has been chosen yet, so all rights are reserved until one is added. For questions, open an issue or contact [@javierdejesusda](https://github.com/javierdejesusda).
