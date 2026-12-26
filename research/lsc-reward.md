---
layout: research
lang: en
ref: lsc-reward
permalink: /research/lsc-reward/
locale: en_US
title: Latent Self-Consistency as a Reward
period: "Ongoing"
context: "Follow-up to Latent Self-Consistency (AAAI 2026)"
description: "Ongoing research on using latent self-consistency as a reward signal for reinforcement learning when answer labels are not available."
---
<section id="tldr" class="rsec lead" markdown="1">
I'm studying whether latent self-consistency can serve as a reward signal for reinforcement learning. The goal is to train language models to reason more reliably without an explicit correct-answer label for every training example.
</section>

<section id="question" class="rsec" markdown="1">
## From choosing answers to training

[Latent Self-Consistency](/research/lsc/) (LSC) compares sampled answers through learned representations and finds where they agree, even when the answers are free-form. So far it has been used at inference time, to choose an answer. I'm now asking whether the same signal is useful during training. In particular, I'm looking at how agreement across responses can provide feedback for group-based reinforcement learning when explicit answer labels are unavailable.
</section>

<section id="challenge" class="rsec" markdown="1">
## Agreement and correctness

Answers that agree are not guaranteed to be correct. If a model is rewarded simply for producing similar responses, it may converge on uninformative or incorrect answers, or the representations themselves may collapse. I'm studying how to keep the consistency signal meaningful while the training objective stays useful for reasoning.

This work is ongoing. I'm evaluating whether training this way improves correctness, and not only agreement.
</section>
