---
layout: research
lang: en
ref: speed
pub: speed2026
permalink: /research/speed/
locale: en_US
title: SPEED
description: "SPEED (Shallow Prefill, dEEp Decode) keeps long prompts only in the lower layers of an LLM while generated tokens use the full depth, cutting long-context inference cost with little change in benchmark scores."
---
<section id="tldr" class="rsec lead" markdown="1">
SPEED keeps a long prompt in the lower layers of a language model and runs only the generated tokens through the full depth. On Llama-3.1-8B, with the prompt in 24 of 32 layers and only the BoS token kept above them, the average benchmark score was 51.2, against 51.4 for the full-depth model. With a 128K-token prompt, the time to the first token fell from 22.90 s to 17.20 s and the active KV cache from 16.016 to 12.016 GiB.
</section>

<section id="problem" class="rsec" markdown="1">
## Why long prompts are expensive

Before a decoder answers a question about a long document, it runs every document token through every layer and stores a key and a value (KV) at each one. It then reads those entries again for every token it generates. A longer document therefore delays the first token and also makes each later token more expensive.

In the full-depth model we studied, generated tokens attended most selectively to the prompt in the middle layers. So we tested whether a model could read the document in its lower layers only, and leave its upper layers to work mainly on the answer in progress.
</section>

<section id="method" class="rsec" markdown="1">
## How SPEED works

In the SPEED-24+BoS configuration, layers 1–24 process and cache the full prompt. Of the tokens on the prompt side, only the beginning-of-sequence token (BoS), which is already part of the input, continues through layers 25–32.

Each generated token passes through all 32 layers and stores its own key and value at every one. In layers 1–24 its query can read the document, BoS, and the answer up to the current token. In layers 25–32 it can read only BoS and the answer so far.

{% include speed-explorer.html %}

The model is trained with the same visibility. In the main study we instruction-tuned Llama-3.1-8B Base for two epochs on 178,502 examples, with the same data and training budget for SPEED and for the full-depth baseline (Full-IT). Each token kept its original sequence position for rotary position encoding.
</section>

<section id="results" class="rsec" markdown="1">
## Results

{% include speed-results.html %}

With 24 layers, the BoS token makes a clear difference: keeping it raised the average from 49.1 to 51.2. The average also hides differences between tasks. Against Full-IT, code rose from 74.6 to 75.4 while instruction following fell from 36.1 to 33.9.

The speedup depends on prompt length. At 1K, per-token latency was about the same, 24.05 ms for Full-IT and 24.15 ms for SPEED-24. At 128K it was 46.96 ms and 38.64 ms, a reduction of 8.32 ms per token (1.22×). We measured this on an RTX PRO 6000 Blackwell at batch size one, with a fixed 128-token continuation and five repetitions.

A lower cutoff costs more quality. With the prompt in 16 layers, active KV memory at 128K was halved, but the average fell to 45.4 and math fell from 46.6 to 40.6. All of these results come from one 32-layer model family with fixed cutoffs (Tables 2 and 15–17).

The [full paper](https://arxiv.org/html/2605.06105v1#S5) also reports the upper-layer decode-attention ablation, stage-aware prefill baselines, and a separate HotpotQA LoRA study.
</section>

<section id="reproduce" class="rsec" markdown="1">
## Reproducing the paper

The `inspect` command needs only the tokenizer and shows which input positions reach the upper layers. The `demo` command loads the released SPEED-24+BoS weights and generates on a GPU. Replace the preset with `full` to run the matched Full-IT checkpoint.

```bash
git clone https://github.com/jeongseokO/SPEED-Official.git
cd SPEED-Official
bash scripts/setup_env.sh
conda activate speed
bash scripts/paper.sh inspect k24-bos
bash scripts/paper.sh demo k24-bos
```

The [reproduction guide](https://github.com/jeongseokO/SPEED-Official/blob/main/docs/reproduction.md) covers instruction tuning, OLMES quality evaluation, and the context-length sweep. It also lists the Hugging Face evaluation settings used in the paper and the patched vLLM settings used by the public runner. The [checkpoints](https://huggingface.co/collections/jeongseokoh/speed-697db36e3a7ac256b25a7edd) are on Hugging Face and the [DocQA training data](https://zenodo.org/records/20057920) is on Zenodo.
</section>
