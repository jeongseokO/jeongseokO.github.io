---
layout: research
lang: en
ref: mobile-gui-agent
permalink: /projects/mobile-gui-agent/
locale: en_US
title: Mobile GUI Agent
period: "2026"
context: "Collaborative research and engineering prototype"
description: "A mobile GUI agent for Android that combines screen understanding with language-model reasoning, and a study of where its execution fails."
---
<section id="tldr" class="rsec lead" markdown="1">
We worked on a mobile GUI agent that uses screen understanding and language-model reasoning to complete tasks on Android. My focus was diagnosing where execution fails, and developing more reliable ways to ground actions and evaluate performance.
</section>

<section id="problem" class="rsec" markdown="1">
## Where agents fail

Mobile GUI agents often know what they need to do but fail to perform the right action. The model may repeatedly tap the wrong control, choose a swipe direction that does not match the execution environment, or treat a failed operation as a successful step. The agent can then fall into long replanning loops even though it has understood the task.
</section>

<section id="approach" class="rsec" markdown="1">
## What we explored

We explored how to build a more reliable pipeline for mobile task automation by combining screen parsing, optical character recognition (OCR), and LLM-based planning and execution. We evaluated different ways of representing the screen and passing feedback to the agent. The goal was to identify which failures came from perception, action grounding, or verification, rather than assuming that a larger model would solve every problem.
</section>

<section id="part" class="rsec" markdown="1">
## My part

I worked on the AndroidWorld evaluation pipeline, analyzed execution and replanning failures, compared screen-parsing and action-execution configurations, and aggregated benchmark results. This involved tracking the outcome and timing of each task, inspecting failure trajectories, and testing changes to how the agent interprets screen evidence and action directions.
</section>
