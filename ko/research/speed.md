---
layout: research
lang: ko
ref: speed
pub: speed2026
permalink: /ko/research/speed/
locale: ko_KR
title: SPEED
description: "SPEED(Shallow Prefill, dEEp Decode)는 긴 프롬프트를 LLM의 하위층에만 남기고 생성 토큰은 모든 층을 쓰게 해, 벤치마크 점수를 거의 유지하면서 긴 문맥 추론 비용을 줄입니다."
---
<section id="tldr" class="rsec tldr" markdown="1">
## TL;DR

언어 모델은 다음 단어를 쓸 때 긴 프롬프트의 어느 부분을 다시 읽어야 할까요? SPEED는 프롬프트를 하위층에 저장하고, 생성하는 토큰은 모든 층에서 처리합니다. Llama-3.1-8B의 32층 중 24층에서 프롬프트를 처리했을 때 평균 점수는 51.2점이었고, 전체 깊이 모델은 51.4점이었습니다. 128K 문맥에서 첫 토큰까지 걸린 시간은 22.90초에서 17.20초로, 활성 KV 캐시는 16.016 GiB에서 12.016 GiB로 줄었습니다.
</section>

<section id="problem" class="rsec" markdown="1">
## 긴 문서가 답변 속도에 미치는 영향

모델이 긴 문서를 읽고 질문 하나에 답한다고 해보겠습니다. 일반적인 디코더는 답을 쓰기 전에 모든 층에서 문서의 각 토큰을 처리하고 키와 값(KV)을 저장합니다. 그리고 답변 토큰을 하나씩 만들 때마다 그 KV를 다시 읽습니다. 그래서 문서 길이는 첫 토큰을 기다리는 시간과 이후 토큰 하나를 생성하는 시간 모두에 영향을 줍니다.

연구진이 살펴본 전체 깊이 모델에서는 답변 토큰이 프롬프트의 특정 위치에 집중하는 경향이 중간층에서 두드러졌습니다. 그렇다면 하위층에서 문서를 읽고 상위층에서는 지금까지 쓴 답변에 집중해도 답을 생성할 수 있을까요?
</section>

<section id="method" class="rsec" markdown="1">
## 토큰 하나로 보는 SPEED

- **문서를 읽습니다.** SPEED-24+BoS는 1–24층에서 프롬프트 전체를 처리하고 KV를 저장합니다. 프롬프트 쪽 토큰 가운데 25–32층까지 올라가는 것은 원래 있던 문장 시작 토큰(BoS) 하나입니다.
- **답을 씁니다.** 답변 토큰은 32층을 모두 거칩니다. 1–24층에서 현재 토큰의 쿼리는 문서, BoS, 현재 위치까지의 답변을 볼 수 있습니다. 25–32층에서는 BoS와 현재 위치까지의 답변을 봅니다. 다음 토큰이 사용할 수 있도록 현재 답변 토큰의 KV는 모든 층에 저장합니다.
- **학습에도 같은 규칙을 적용합니다.** 주 실험에서는 Llama-3.1-8B Base를 178,502개 예시로 두 에포크 동안 instruction tuning했습니다. 전체 깊이 기준 모델(Full-IT)과 SPEED의 데이터와 학습량을 맞췄고, 회전 위치 인코딩(RoPE)에는 각 토큰의 원래 위치를 사용했습니다.

{% include speed-explorer.html %}
</section>

<section id="results" class="rsec" markdown="1">
## 프롬프트를 처리하는 층 수를 줄이면 무엇이 달라질까?

{% include speed-results.html %}

- **24층에서는 BoS 하나가 품질에 영향을 줍니다.** BoS를 상위층에 남겼을 때 평균 점수가 49.1에서 51.2로 올랐습니다. 과제별 변화는 달랐습니다. Full-IT와 비교하면 코드 점수는 74.6에서 75.4로 올랐고 지시 따르기는 36.1에서 33.9로 낮아졌습니다.
- **문서가 길어질수록 디코딩 시간 차이가 커집니다.** 1K에서는 토큰당 시간이 전체 깊이 24.05 ms, SPEED-24 24.15 ms였습니다. 128K에서는 각각 46.96 ms와 38.64 ms로, 토큰마다 8.32 ms가 줄었습니다(1.22배속). RTX PRO 6000 Blackwell 한 장에서 배치 크기 1, 출력 길이 128토큰으로 맞춰 다섯 번 측정한 값입니다.
- **16층에서는 메모리와 품질의 교환이 커집니다.** BoS를 남긴 모델은 128K에서 활성 KV 메모리를 절반으로 줄였고 평균 45.4점을 기록했습니다. 수학 점수는 Full-IT의 46.6에서 40.6으로 내려갔습니다. 이 수치는 32층 Llama 모델과 고정된 층 수에서 얻은 결과입니다(표 2, 15–17).

[논문 본문](https://arxiv.org/html/2605.06105v1#S5)에는 상위층에서 이전 답변 토큰을 볼 수 없게 한 대조 실험, POP·SwiftKV와의 효율 비교, HotpotQA LoRA 실험도 있습니다.
</section>

<section id="reproduce" class="rsec" markdown="1">
## 실험 재현하기

먼저 토크나이저만 받아 어떤 입력 위치가 상위층에 남는지 확인할 수 있습니다. GPU에서는 같은 설정으로 공개 SPEED-24+BoS 가중치를 불러와 답변을 생성합니다. 비교할 때는 모델 설정을 `full`로 바꾸면 함께 학습한 Full-IT 체크포인트가 선택됩니다.

```bash
git clone https://github.com/jeongseokO/SPEED-Official.git
cd SPEED-Official
bash scripts/setup_env.sh
conda activate speed
bash scripts/paper.sh inspect k24-bos
bash scripts/paper.sh demo k24-bos
```

재현 가이드에는 instruction tuning, OLMES 품질 평가, 문맥 길이별 속도 측정 명령이 있습니다. 논문에서 사용한 Hugging Face 평가 조건과 공개 실행기가 사용하는 vLLM 설정도 확인할 수 있습니다.

<div class="pub-links"><a class="chip chip--accent" href="https://github.com/jeongseokO/SPEED-Official/blob/main/docs/reproduction.md">재현 가이드</a> <a class="chip" href="https://huggingface.co/collections/jeongseokoh/speed-697db36e3a7ac256b25a7edd">체크포인트</a> <a class="chip" href="https://zenodo.org/records/20057920">DocQA 학습 데이터</a></div>
</section>
