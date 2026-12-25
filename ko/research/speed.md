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
<section id="tldr" class="rsec lead" markdown="1">
SPEED는 긴 프롬프트를 언어 모델의 하위층에만 저장하고, 생성하는 토큰만 모든 층을 거치게 합니다. Llama-3.1-8B에서 프롬프트를 32층 중 24층에만 저장하고 그 위에는 BoS 토큰 하나만 남겼을 때 벤치마크 평균은 51.2점이었습니다(전체 깊이 모델 51.4점). 128K 프롬프트에서 첫 토큰까지 걸린 시간은 22.90초에서 17.20초로, 활성 KV 캐시는 16.016 GiB에서 12.016 GiB로 줄었습니다.
</section>

<section id="problem" class="rsec" markdown="1">
## 긴 프롬프트가 비싼 이유

디코더는 긴 문서에 대한 질문에 답하기 전에 문서의 모든 토큰을 모든 층에서 처리하고, 층마다 키와 값(KV)을 저장합니다. 그리고 답변 토큰을 하나 만들 때마다 그 KV를 다시 읽습니다. 그래서 문서가 길어지면 첫 토큰이 늦게 나오고, 이후 토큰 하나를 만드는 비용도 커집니다.

저희가 살펴본 전체 깊이 모델에서는 생성 토큰이 프롬프트의 특정 위치에 집중하는 경향이 중간층에서 가장 뚜렷했습니다. 그래서 문서는 하위층에서만 읽고, 상위층은 주로 지금 쓰고 있는 답변을 처리하게 해도 되는지 실험했습니다.
</section>

<section id="method" class="rsec" markdown="1">
## 방법

SPEED-24+BoS 설정에서는 1–24층이 프롬프트 전체를 처리하고 KV를 저장합니다. 프롬프트 쪽 토큰 가운데 25–32층까지 올라가는 것은 입력에 원래 있던 문장 시작 토큰(BoS) 하나뿐입니다.

생성 토큰은 32층을 모두 거치고, 모든 층에 자기 KV를 저장합니다. 1–24층에서는 문서, BoS, 현재 토큰까지의 답변을 볼 수 있습니다. 25–32층에서는 BoS와 지금까지의 답변만 볼 수 있습니다.

{% include speed-explorer.html %}

학습할 때도 같은 규칙을 적용했습니다. 주 실험에서는 Llama-3.1-8B Base를 178,502개 예시로 두 에포크 동안 instruction tuning했고, SPEED와 전체 깊이 기준 모델(Full-IT)의 데이터와 학습량을 똑같이 맞췄습니다. 회전 위치 인코딩(RoPE)에는 각 토큰의 원래 위치를 썼습니다.
</section>

<section id="results" class="rsec" markdown="1">
## 결과

{% include speed-results.html %}

24층에서는 BoS를 남기는지가 점수에 뚜렷한 차이를 만들었습니다. BoS를 상위층에 남기자 평균이 49.1에서 51.2로 올랐습니다. 과제별로는 차이가 있어서, Full-IT와 비교하면 코드 점수는 74.6에서 75.4로 올랐고 지시 따르기는 36.1에서 33.9로 떨어졌습니다.

속도 이득은 프롬프트 길이에 따라 달라집니다. 1K에서는 토큰당 시간이 Full-IT 24.05 ms, SPEED-24 24.15 ms로 거의 같았습니다. 128K에서는 각각 46.96 ms와 38.64 ms로, 토큰마다 8.32 ms가 줄었습니다(1.22배). RTX PRO 6000 Blackwell에서 배치 크기 1, 출력 128토큰으로 다섯 번 측정한 값입니다.

프롬프트를 더 적은 층에만 저장하면 품질이 더 떨어집니다. 16층에서는 128K에서 활성 KV 메모리가 절반으로 줄었지만 평균은 45.4점으로 내려갔고, 수학은 46.6에서 40.6으로 떨어졌습니다. 이 결과는 모두 32층 모델 한 계열에서 층 수를 고정하고 얻은 것입니다(표 2, 15–17).

[논문 본문](https://arxiv.org/html/2605.06105v1#S5)에는 상위층에서 이전 답변 토큰을 볼 수 없게 한 대조 실험, POP·SwiftKV와의 효율 비교, HotpotQA LoRA 실험도 있습니다.
</section>

<section id="reproduce" class="rsec" markdown="1">
## 실험 재현하기

`inspect`는 토크나이저만 받아서 어떤 입력 위치가 상위층까지 올라가는지 보여 줍니다. `demo`는 공개된 SPEED-24+BoS 가중치를 불러와 GPU에서 답변을 생성합니다. 설정 이름을 `full`로 바꾸면 비교용으로 함께 학습한 Full-IT 체크포인트를 씁니다.

```bash
git clone https://github.com/jeongseokO/SPEED-Official.git
cd SPEED-Official
bash scripts/setup_env.sh
conda activate speed
bash scripts/paper.sh inspect k24-bos
bash scripts/paper.sh demo k24-bos
```

[재현 가이드](https://github.com/jeongseokO/SPEED-Official/blob/main/docs/reproduction.md)에는 instruction tuning, OLMES 품질 평가, 문맥 길이별 속도 측정 방법이 있습니다. 논문에서 쓴 Hugging Face 평가 설정과 공개 실행기가 쓰는 vLLM 패치 설정도 정리해 두었습니다. [체크포인트](https://huggingface.co/collections/jeongseokoh/speed-697db36e3a7ac256b25a7edd)는 Hugging Face에, [DocQA 학습 데이터](https://zenodo.org/records/20057920)는 Zenodo에 있습니다.
</section>
