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
<section id="tldr" class="rsec tldr" markdown="1">
## TL;DR

How much of a long prompt does a language model need to read again when it writes the next word? SPEED keeps the prompt in the lower layers and carries each generated token through the full network. On Llama-3.1-8B, using 24 of 32 layers for the prompt gave an average benchmark score of 51.2, compared with 51.4 for full attention. At 128K context the first token arrived in 17.20 s versus 22.90 s, and the active KV cache fell from 16.016 to 12.016 GiB.
</section>

<section id="problem" class="rsec" markdown="1">
## Why long prompts are expensive

Consider a model answering one question about a long document. Before answering, a conventional decoder runs every document token through every layer and stores a key and value (KV) there. To generate each new token, it reads those stored entries again. The document therefore affects both the wait for the first token and the cost of every subsequent token.

In the full-depth model studied here, generated tokens attended most selectively to the prompt in the middle layers. That observation motivated a direct test. Could the model answer using the document in the lower layers, while its upper layers worked chiefly on the answer in progress?
</section>

<section id="method" class="rsec" markdown="1">
## Follow one token through SPEED

- **Read the document.** In SPEED-24+BoS, layers 1–24 process and cache the full prompt. Of the prompt-side tokens, only the existing beginning-of-sequence token (BoS) continues through layers 25–32.
- **Start an answer.** Each answer token passes through all 32 layers. In layers 1–24 its query can read the document, BoS, and the answer up to the current token. In layers 25–32 its query can read BoS and the answer so far. Its own key and value are stored at every layer for the next step.
- **Train with the same visibility.** The main study instruction-tuned Llama-3.1-8B Base for two epochs on 178,502 examples. Full-IT and SPEED used the same data and training budget. Each token kept its original sequence position for rotary position encoding.

{% include speed-explorer.html %}
</section>

<section id="results" class="rsec" markdown="1">
## What changes as the prompt gets shallower?

{% include speed-results.html %}

- **At 24 layers, one anchor changes the quality result.** Keeping BoS raised the average from 49.1 to 51.2. The average also hides a trade-off. Against Full-IT, code rose from 74.6 to 75.4 while instruction following fell from 36.1 to 33.9.
- **The benefit depends on prompt length.** At 1K, per-token latency was 24.05 ms for full attention and 24.15 ms for SPEED-24. At 128K it was 46.96 and 38.64 ms, respectively. The 1.22× speedup at 128K corresponds to an 8.32 ms reduction per token. The benchmark used batch size one on an RTX PRO 6000 Blackwell with a fixed 128-token continuation and five repetitions.
- **A lower cutoff gives up more quality.** At 16 layers, the BoS model halved active KV memory at 128K and scored 45.4 on average. Math fell from 46.6 to 40.6. These results cover one 32-layer model family and fixed cutoffs (Tables 2 and 15–17).

The [full paper](https://arxiv.org/html/2605.06105v1#S5) also reports the upper-layer decode-attention ablation, stage-aware prefill baselines and a separate HotpotQA LoRA study.
</section>

<section id="reproduce" class="rsec" markdown="1">
## Reproduce the paper

Start with the tokenizer-only example to see which input positions reach the upper layers. The same preset loads the released SPEED-24+BoS weights for generation on a GPU. Use `full` to run the matched Full-IT checkpoint.

```bash
git clone https://github.com/jeongseokO/SPEED-Official.git
cd SPEED-Official
bash scripts/setup_env.sh
conda activate speed
bash scripts/paper.sh inspect k24-bos
bash scripts/paper.sh demo k24-bos
```

The guide includes instruction tuning, OLMES quality evaluation and the context-length sweep. It identifies the Hugging Face evaluation settings used in the paper and the patched vLLM settings used by the public runner.

<div class="pub-links"><a class="chip chip--accent" href="https://github.com/jeongseokO/SPEED-Official/blob/main/docs/reproduction.md">Reproduction guide</a> <a class="chip" href="https://huggingface.co/collections/jeongseokoh/speed-697db36e3a7ac256b25a7edd">Checkpoints</a> <a class="chip" href="https://zenodo.org/records/20057920">DocQA training data</a></div>
</section>
