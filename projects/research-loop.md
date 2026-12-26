---
layout: research
lang: en
ref: research-loop
permalink: /projects/research-loop/
locale: en_US
title: Research Loop
period: "2026 – Present"
context: "Independent software project"
description: "Research Loop is an AI research workspace that keeps questions, papers, experiments, results, and decisions in one place."
---
<section id="tldr" class="rsec lead" markdown="1">
Research Loop is an AI research workspace that I design and develop. It keeps questions, papers, experiments, results, and decisions in one place and connects them with AI agents, so that researchers can return to their work without losing the context behind it. It runs on the web at [airesearchloop.com](https://airesearchloop.com/).
</section>

<section id="why" class="rsec" markdown="1">
## Why I started it

A question becomes a hypothesis, experiments change the hypothesis, and the evidence often ends up scattered across notebooks, chat histories, documents, and code. This is even harder to follow when several people and AI agents work on a project over a long period.

The front page of the app opens with the kind of question I wanted it to answer: why did we pick 8 heads last week? The answer usually exists, but one part is in a table of a paper, another in an experiment, and the rest in a meeting or a chat with an AI. I started building Research Loop so that these parts stay connected and the reasoning can be followed later.
</section>

<section id="design" class="rsec" markdown="1">
## What I designed it around

Coming back to a project usually involves three steps: opening the conditions agreed on last week, checking the original record behind an unexpected result, and attaching that evidence to the next experiment. At each step it should be clear where something came from, whose it is, and what has been saved. I settled on four rules.

- Things stay where you put them. Search, tags, and filters are other ways to reach the same record, and an AI's reading of a record does not move it.
- A result leads back to its evidence. Sources in a conversation, citations in a note, cards on a board, and tasks all open the original record. If there is no source, the app says so.
- An action says what it affects. Taking a card off a board, moving a page, and ending its sharing have different consequences, so each is named for what it does.
- The person who asked decides. An AI's suggestion can be edited or turned down, and reading, editing, and sharing each have their own permission.
</section>

<section id="features" class="rsec" markdown="1">
## What you can do with it

<figure class="figure">
  <div class="figure__scroll" tabindex="0" role="region" aria-label="Research Loop board">
    <img src="{{ '/assets/img/research-loop-space.webp' | relative_url }}" alt="A Space board in Research Loop. A sticky note asking whether 8 and 16 heads also tie on long sentences is linked to an experiment table, next to two analysis cards and a question card." width="720" height="520" loading="lazy">
  </div>
  <figcaption>A Space board in the demo project, with the interface in Korean. The note asks whether 8 and 16 attention heads also tie on long sentences, and it is linked to the experiment that lists the translation scores.</figcaption>
</figure>

- Questions, papers, experiments, analyses, and meeting notes are linked pages in folders you arrange yourself. A page can hold tables, equations, charts drawn from its data, and diagrams that are read one step at a time.
- Two panes with tabs keep a paper open next to notes or an experiment, and your place in each is kept when you move between projects.
- Space is a shared board that links records, notes, and handwriting. Its meeting mode keeps the agenda, notes, decisions, and next tasks together.
- Tasks carry an owner, a deadline, and the records they belong to. A journal gathers what was saved each day, and by whom.
- Reports open with the current answer to each research question and the evidence for it. Slides are edited in the app and can be exported to PowerPoint.
</section>

<section id="agents" class="rsec" markdown="1">
## Working with AI agents

<figure class="figure">
  <div class="figure__scroll" tabindex="0" role="region" aria-label="Conversation with an AI agent in Research Loop">
    <img src="{{ '/assets/img/research-loop-ai.webp' | relative_url }}" alt="A conversation in Research Loop. Asked what changes between 8 and 16 heads, the agent answers that both score 25.8 BLEU while the width per head halves from 64 to 32 dimensions, with a small diagram and a citation to Table 3 of Vaswani et al. (2017)." width="720" height="520" loading="lazy">
  </div>
  <figcaption>A sample conversation in the demo project. The answer cites the table it relies on, and it can be saved as a note.</figcaption>
</figure>

Research Loop connects to Claude, Claude Code, Codex, ChatGPT, and Gemini CLI through the Model Context Protocol (MCP), so an agent can read and write the same records as the team. The [connection guide](https://airesearchloop.com/guide/ai) covers each client.

What an agent can do is limited by its owner's permissions, the owner's role in the project, and the access approved for that agent. An edit sent as a review request is not applied until someone on the project approves it, and records show which AI wrote them and for whom.

Questions can also be sent from the web app or a phone to the agent running on your own computer. It answers with the subscription you already have, and commands that need approval can be approved from a paired device.

Because much of the text in a project is now written by agents, the server also gives them writing guides. They ask for claims matched to the evidence, values for each run when there are only a few, and speculation labeled as speculation.
</section>

<section id="built" class="rsec" markdown="1">
## How it is built

I design and develop the product and its AI integrations: the web app, the database, the MCP server, and the plugins for AI clients. The app is written in TypeScript, with Supabase for accounts and data and Cloudflare Workers for hosting. Changes are stored as an append-only log, which is how the app can show who changed what and when. The interface is available in Korean, English, Japanese, and French, and works on phones.
</section>

<section id="references" class="rsec" markdown="1">
## Sources behind the design

- Schnell, [Ten Simple Rules for a Computational Biologist's Laboratory Notebook](https://doi.org/10.1371/journal.pcbi.1004385) (2015), on keeping records in the order they happened, with a separate order for the reader
- Sandve et al., [Ten Simple Rules for Reproducible Computational Research](https://doi.org/10.1371/journal.pcbi.1003285) (2013), on keeping observed values, assumptions, and judgments apart
- Iqbal and Horvitz, [Disruption and Recovery of Computing Tasks](https://doi.org/10.1145/1240624.1240730) (2007), on returning to work after an interruption
- Amershi et al., [Guidelines for Human-AI Interaction](https://doi.org/10.1145/3290605.3300233) (2019), on showing what a suggestion would affect and making it easy to decline
- Buçinca et al., [To Trust or to Think](https://doi.org/10.1145/3449287) (2021), on when asking people to stop and check an AI's answer helps
- Larkin and Simon, [Why a Diagram is (Sometimes) Worth Ten Thousand Words](https://doi.org/10.1111/j.1551-6708.1987.tb00863.x) (1987), on when a diagram makes reasoning easier than text
- Lipton and Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341), and Agarwal et al., [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), for the writing guides
</section>
