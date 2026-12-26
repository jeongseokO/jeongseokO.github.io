---
layout: research
lang: en
ref: paperinsight
permalink: /projects/paperinsight/
locale: en_US
title: PaperInsight
period: "2026"
context: "Collaborative prototype"
description: "PaperInsight is an interactive tool for reading scientific papers through an editable knowledge graph linked to the original text."
---
<section id="tldr" class="rsec lead" markdown="1">
PaperInsight is an interactive tool for reading scientific papers. It helps readers build and refine a knowledge graph of the paper, while keeping each claim connected to the text it came from. The [web prototype](https://paper-insight.yrotciv.workers.dev/) is live.
</section>

<section id="why" class="rsec" markdown="1">
## Why a graph

To understand a paper, readers need to see how its motivation, assumptions, methods, and results fit together. A conventional AI summary can hide those relationships and make it difficult to tell which parts of the original paper actually support a claim.

Our team built PaperInsight as an AI-assisted visualization workspace for this. Users load a paper from arXiv and work with an interactive graph of its concepts and claims. They can organize the paper according to their own understanding, inspect the original text, and revise the connections the AI generated. The tool is meant to support the reader's reasoning, so it does not replace the paper with a fixed summary.
</section>

<section id="features" class="rsec" markdown="1">
## What you can do with it

<figure class="figure">
  <div class="figure__scroll" tabindex="0" role="region" aria-label="PaperInsight with a paper and its graph">
    <img src="{{ '/assets/img/paperinsight-graph.webp' | relative_url }}" alt="PaperInsight in split view. On the left, five sentences of the Latent Self-Consistency abstract are highlighted in different colors; on the right, the same sentences are nodes in matching colors, joined by arrows from the problem to the method and its results." width="720" height="463" loading="lazy">
  </div>
  <figcaption>The abstract of my <a href="https://arxiv.org/abs/2508.18395">LSC paper</a> in PaperInsight. Five sentences are turned into nodes and linked, and each node keeps the color of its highlight in the text. Parts of the interface are in Korean.</figcaption>
</figure>

- An arXiv link or ID loads the full text with its sections, equations, figures, and tables. The view can show the paper, the graph, or both.
- A sentence, equation, figure, or table becomes a node when you select it. Nodes can be colored, titled, commented on, linked, and grouped into clusters.
- Each node opens the passage it came from, and another click returns you to where you were reading.
- The AI labels links between sentences as support, counterargument, explanation, elaboration, or example. Sentences it rates as more relevant appear in heavier type.
- Papers, graphs, and notes are saved in the browser and can be exported to a file.
</section>

<section id="companion" class="rsec" markdown="1">
## Where the AI steps in

A companion in the margin answers questions about the paper and can suggest a note, a link, or a cluster for the graph. Because the graph is meant to hold the reader's own understanding, the companion shows each suggestion before anything changes and adds it only when the reader accepts.

It is also told to suggest links only where the relation is clear, and to leave existing nodes and links alone when it organizes a graph. Readers can set how often it speaks up, or turn its suggestions off.
</section>

<section id="part" class="rsec" markdown="1">
## User study and my part

I organized user studies, collected information about how people read and annotate papers with and without the tool, and helped prepare the evaluation. We examined how users selected and structured information, how they used the AI-generated graph, and how they referred back to the original paper. The study was exploratory, so it does not show that the tool improves comprehension.
</section>

<section id="built" class="rsec" markdown="1">
## Built with

The prototype runs in the browser and is hosted on Cloudflare Workers. It uses React Flow for the graph and KaTeX for equations.
</section>
