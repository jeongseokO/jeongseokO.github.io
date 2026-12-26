---
layout: research
lang: en
ref: mobile-gui-agent
permalink: /projects/mobile-gui-agent/
locale: en_US
title: Mobile GUI Agent
period: "2026"
context: "Collaborative research and engineering prototype, team of three"
description: "Making an Android GUI agent work with small on-device models: a 68M-parameter screen parser, a single-LLM loop, and reuse of a cloud agent's experience, evaluated on AndroidWorld."
---
<section id="tldr" class="rsec lead" markdown="1">
We studied how to run an Android GUI agent on the phone itself, which would keep screenshots private and avoid a paid cloud call at every step. We started from EcoAgent, a framework that splits the work between the device and the cloud, found out why it breaks down with small on-device models, and worked on the causes in three ways. On the 116 tasks of AndroidWorld, our screen parser with one cloud LLM solved 42 tasks, against 29 for the best EcoAgent setup we ran, with 77% less time per task and 83% less local GPU memory.
</section>

<section id="problem" class="rsec" markdown="1">
## Why the baseline failed

EcoAgent uses three models at each step. A cloud planner writes the plan, an on-device executor acts on the screen, and an on-device observer checks the result and asks for a new plan when a step fails. With GPT-6-luna in every role it solved 25 of 116 tasks. When execution and observation moved to 2B vision-language models (ShowUI-2B and Qwen2-VL-2B), it solved 9, and a stronger planner did not change that.

The logs pointed to the device side. The executor kept repeating wrong actions, and 92% of episodes ended by using up the loop budget. In a sample of 56 tasks the observer approved 95% of the steps, so replanning rarely started. Constraining the output format and using larger on-device models (UI-TARS-1.5-7B and Qwen3-VL-8B) brought the total to 29 at best, at 525&nbsp;s per task and 24.5&nbsp;GB of local GPU memory.
</section>

<section id="parser" class="rsec" markdown="1">
## Mobile Screen Parser

The Mobile Screen Parser (MSP) turns a screenshot into a list of its elements, each with a type, box, text, icon name, and on/off state. It joins a YOLO11-L detector (ScreenParser) that we fine-tuned, PP-OCRv5, and a set of merge rules, about 68M parameters in all. We collected 6,616 training screens by exploring the emulator at random, and labeled them automatically by matching the accessibility tree against OCR so that only visible elements count.

<div class="table-scroll" tabindex="0" role="region" aria-label="Screen parsing results" markdown="1">

| System | Typed F1, general apps | Typed F1, added apps | Time per screen |
|---|---:|---:|---:|
| MSP | 0.902 | 0.928 | 0.25 s |
| Qwen3-VL-2B, fine-tuned on the same data | 0.823 | 0.847 | 7.8 s |
| Qwen3-VL-2B, zero-shot | 0.130 | 0.135 | 10.9 s |
| OmniParser v2, zero-shot | 0.118 | 0.250 | not recorded |

</div>

Typed F1 counts an element as correct when its box overlaps the true one (IoU of at least 0.5) and its type matches. The test screens were held out: 150 from 23 general apps, and 61 from three apps we added because the first model was weak on them. The Qwen3-VL times are medians under concurrent requests on different GPUs, so the speed gap is approximate.
</section>

<section id="pipeline" class="rsec" markdown="1">
## One LLM on parsed screens

We replaced the planner, executor, and observer with a single LLM. It reads the goal, its recent actions, and the parsed elements, and picks an element by its ID, which code then turns into a tap.

<div class="table-scroll" tabindex="0" role="region" aria-label="AndroidWorld results by pipeline" markdown="1">

| System | Tasks solved, of 116 | Time per task | Local GPU memory |
|---|---:|---:|---:|
| EcoAgent, GPT-6-luna in every role | 25 | 257 s | no local model |
| EcoAgent, GPT-6-luna with 7B and 8B on-device models | 29 | 525 s | 24.5 GB |
| MSP with GPT-6-luna | 42 | 123 s | 4.1 GB |
| MSP with Qwen3-8B, fully local | 12 | not recorded | not recorded |

</div>

Ten of the 13 additional tasks ask for information on the screen, a kind of task on which the 29-task setup solved none of 25. This comparison changes the control loop and action rules along with the parser. To look at the parser alone, we re-ran the same agent with OmniParser in place of MSP, and it solved 27 tasks instead of 37. With one run per task, that difference is suggestive rather than conclusive (exact McNemar p = 0.064).

When GPT-6-luna also saw the screenshot, it solved 51 tasks in 103&nbsp;s each. That run used a different seed and action interface, so it is not a direct comparison with the 42.
</section>

<section id="experience" class="rsec" markdown="1">
## Reusing a cloud agent's experience

A cloud agent built on GPT-6.1-terra had collected 3,628 step records and 67 verified routes, mostly for opening apps, while solving AndroidWorld tasks. We gave this memory to local Qwen3-VL models without training them. Used as it was, it did not help, because the local models broke the interface it assumes. They answered on a 0–1000 grid where the controller expects pixels, for example, or miscopied long target IDs. Contract-First Implantation (CFI) probes a model for such gaps and adds small adapters that repair them, so that the memory can be used.

<div class="table-scroll" tabindex="0" role="region" aria-label="Results of reusing a cloud agent's memory" markdown="1">

| Local model | Alone | Memory as it was | Memory with CFI |
|---|---:|---:|---:|
| Qwen3-VL-8B | 11 | 9 | 40 |
| Qwen3-VL-32B | 18 | 16 | 45 |

</div>

The numbers are tasks solved, of 116. The adapters were developed from failures on these same tasks, so these are development results. A separate check on a new seed found that the gains hold. The memory and CFI made little difference to the cloud agent that sees the screenshot, which went from 51 to 52 tasks and took 47% longer.
</section>

<section id="tools" class="rsec" markdown="1">
## Models and tools

<div class="table-scroll" tabindex="0" role="region" aria-label="Models and tools" markdown="1">

| Role | What we used |
|---|---|
| Benchmark and baseline | AndroidWorld, EcoAgent |
| Cloud LLMs | GPT-6-luna, GPT-6.1-terra |
| Local models | ShowUI-2B, UI-TARS (2B, 1.5-7B), Qwen2-VL-2B, Qwen3-VL (2B, 8B, 32B), Qwen3-8B |
| Screen parsing | YOLO11-L (ScreenParser), PP-OCRv5, compared with OmniParser |
| Serving | vLLM, AWQ quantization for the 32B model |

</div>
</section>

<section id="limits" class="rsec" markdown="1">
## Limits

Each agent result is one run per task on one seed. MSP was trained on the apps that AndroidWorld uses, though on different episodes, and its typed F1 falls to about 0.5 on apps it has never seen. The cloud agent's memory was also collected on AndroidWorld task templates, so the results do not show how well it carries over to other tasks. We have not yet evaluated a fully local agent that combines the three parts.
</section>

<section id="part" class="rsec" markdown="1">
## My part

I worked on the AndroidWorld evaluation pipeline, analyzed execution and replanning failures, compared screen-parsing and action-execution configurations, and aggregated benchmark results. This involved tracking the outcome and timing of each task, inspecting failure trajectories, and testing changes to how the agent interprets screen evidence and action directions.
</section>

<section id="references" class="rsec" markdown="1">
## References

- Rawles et al., [AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents](https://arxiv.org/abs/2405.14573)
- Yi et al., [EcoAgent: An Efficient Device-Cloud Collaborative Multi-Agent Framework for Mobile Automation](https://arxiv.org/abs/2505.05440)
- Gurbuz et al., [ScreenParse: Moving Beyond Sparse Grounding with Complete Screen Parsing Supervision](https://arxiv.org/abs/2602.14276)
- Lu et al., [OmniParser for Pure Vision Based GUI Agent](https://arxiv.org/abs/2408.00203)
- Cui et al., [PaddleOCR 3.0 Technical Report](https://arxiv.org/abs/2507.05595)
- Bai et al., [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)
- Lin et al., [ShowUI: One Vision-Language-Action Model for GUI Visual Agent](https://arxiv.org/abs/2411.17465)
- Qin et al., [UI-TARS: Pioneering Automated GUI Interaction with Native Agents](https://arxiv.org/abs/2501.12326)
</section>
