---
layout: research
lang: ko
ref: lsc-reward
permalink: /ko/research/lsc-reward/
locale: ko_KR
title: Latent Self-Consistency as a Reward
period: "진행 중"
context: "Latent Self-Consistency(AAAI 2026)의 후속 연구"
description: "정답 레이블이 없을 때 latent self-consistency를 강화학습의 보상 신호로 쓰는 방법에 대한 진행 중인 연구입니다."
---
<section id="tldr" class="rsec lead" markdown="1">
Latent self-consistency를 강화학습의 보상 신호로 쓸 수 있는지 연구하고 있습니다. 모든 학습 데이터에 정답 레이블을 붙이지 않고도 언어 모델이 더 안정적으로 추론하도록 학습시키는 것이 목표입니다.
</section>

<section id="question" class="rsec" markdown="1">
## 답을 고르는 신호를 학습에 쓰기

[Latent Self-Consistency](/ko/research/lsc/)(LSC)는 샘플링한 답변들을 학습된 표현으로 비교해 서로 일치하는 답변을 찾습니다. 답변의 형식이 자유로워도 쓸 수 있지만, 지금까지는 추론 단계에서 답을 고르는 데 사용했습니다. 이번 연구에서는 같은 신호가 학습에도 도움이 되는지 확인하려고 합니다. 특히 정답 레이블이 없을 때, 여러 응답이 일치하는 정도를 그룹 기반 강화학습의 피드백으로 활용하는 방법을 살펴보고 있습니다.
</section>

<section id="challenge" class="rsec" markdown="1">
## 일치하는 답과 맞는 답

답변이 서로 일치한다고 해서 정답이라는 보장은 없습니다. 비슷한 응답을 냈다는 이유만으로 보상을 주면 모델이 내용 없는 답이나 틀린 답으로 수렴할 수 있고, 표현 자체가 붕괴(collapse)할 수도 있습니다. 그래서 일관성 신호의 의미를 잃지 않으면서 추론 학습에도 도움이 되는 학습 목표를 찾고 있습니다.

아직 진행 중인 연구입니다. 이렇게 학습했을 때 답변의 일치도뿐 아니라 정확도도 높아지는지 평가하고 있습니다.
</section>
