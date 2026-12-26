---
layout: research
lang: ko
ref: paperinsight
permalink: /ko/projects/paperinsight/
locale: ko_KR
title: PaperInsight
period: "2026"
context: "공동 개발 프로토타입"
description: "PaperInsight는 원문과 연결된 지식 그래프를 직접 고쳐 가며 논문을 읽는 인터랙티브 도구입니다."
---
<section id="tldr" class="rsec lead" markdown="1">
PaperInsight는 논문을 읽으면서 지식 그래프를 만들고 다듬는 인터랙티브 도구입니다. 그래프에 담긴 주장은 각각 논문 원문의 해당 부분과 연결됩니다. 지금 [웹 프로토타입](https://paper-insight.yrotciv.workers.dev/)을 써 볼 수 있습니다.
</section>

<section id="why" class="rsec" markdown="1">
## 그래프로 읽는 이유

논문을 이해하려면 연구 동기, 가정, 방법, 결과가 어떻게 맞물리는지 파악해야 합니다. 일반적인 AI 요약만 읽으면 이런 관계가 가려지기 쉽고, 어떤 주장이 원문의 어느 부분에 근거하는지 알기 어려울 수 있습니다.

그래서 저희 팀은 AI의 도움을 받아 논문을 시각적으로 정리하는 워크스페이스를 만들었습니다. arXiv 논문을 불러오면 논문의 개념과 주장이 그래프로 나타나고, 독자는 자신이 이해한 대로 그래프를 정리할 수 있습니다. 원문을 확인하면서 AI가 만든 연결을 고칠 수도 있습니다. 정해진 요약으로 논문을 대신하지 않고, 독자가 스스로 생각하며 읽도록 돕는 도구입니다.
</section>

<section id="features" class="rsec" markdown="1">
## 할 수 있는 일

<figure class="figure">
  <div class="figure__scroll" tabindex="0" role="region" aria-label="PaperInsight의 논문과 그래프 화면">
    <img src="{{ '/assets/img/paperinsight-graph.webp' | relative_url }}" alt="PaperInsight의 분할 화면. 왼쪽에는 Latent Self-Consistency 논문 초록의 다섯 문장이 서로 다른 색으로 표시돼 있고, 오른쪽에는 같은 문장이 같은 색의 노드로 놓여 문제에서 방법, 결과로 화살표가 이어진다." width="720" height="463" loading="lazy">
  </div>
  <figcaption>제 <a href="https://arxiv.org/abs/2508.18395">LSC 논문</a>의 초록을 PaperInsight에서 연 화면입니다. 문장 다섯 개를 노드로 만들어 연결했고, 노드는 본문에 표시한 색을 그대로 따릅니다.</figcaption>
</figure>

- arXiv 링크나 ID를 넣으면 절 구성과 수식, 그림, 표까지 본문을 불러옵니다. 논문만, 그래프만, 또는 둘을 나란히 볼 수 있습니다.
- 문장이나 수식, 그림, 표를 고르면 노드가 됩니다. 노드에 색과 제목, 코멘트를 붙이고, 서로 연결하거나 클러스터로 묶을 수 있습니다.
- 노드에서 그 내용이 나온 본문을 열고, 한 번 더 눌러 읽던 자리로 돌아옵니다.
- AI가 문장 사이의 관계를 지지, 반박·반례, 설명, 상세화, 예시로 나눠 표시합니다. 관련도가 높다고 본 문장은 더 굵게 보입니다.
- 논문과 그래프, 메모는 브라우저에 저장되고 파일로 내보낼 수 있습니다.
</section>

<section id="companion" class="rsec" markdown="1">
## AI가 돕는 범위

논문 옆에는 AI 도우미가 있어 논문에 대한 질문에 답하고, 그래프에 넣을 메모나 연결, 묶음을 제안합니다. 그래프에는 읽는 사람의 이해가 담겨야 하므로, 제안은 반영하기 전에 먼저 보여 주고 읽는 사람이 승인한 것만 추가합니다.

AI 도우미에게는 관계가 분명한 곳에만 연결을 제안하고, 그래프를 정리할 때 이미 있는 노드와 연결은 건드리지 않도록 지시해 두었습니다. 얼마나 자주 말을 걸지는 읽는 사람이 정하고, 제안을 아예 끌 수도 있습니다.
</section>

<section id="part" class="rsec" markdown="1">
## 사용자 연구와 맡은 일

저는 사용자 연구를 준비하고 진행했습니다. 도구를 쓸 때와 쓰지 않을 때 사람들이 논문을 어떻게 읽고 메모하는지 조사했고, 평가 준비도 도왔습니다. 저희는 참가자가 정보를 어떻게 고르고 정리하는지, AI가 만든 그래프를 어떻게 활용하는지, 원문을 어떻게 다시 찾아보는지 살펴봤습니다. 탐색적인 연구였기 때문에, 이 도구가 논문 이해를 높인다는 결론을 내릴 수 있는 것은 아닙니다.
</section>

<section id="built" class="rsec" markdown="1">
## 사용한 기술

프로토타입은 브라우저에서 동작하고 Cloudflare Workers에서 호스팅합니다. 그래프에는 React Flow, 수식에는 KaTeX를 썼습니다.
</section>
