---
layout: research
lang: ko
ref: mobile-gui-agent
permalink: /ko/projects/mobile-gui-agent/
locale: ko_KR
title: Mobile GUI Agent
period: "2026"
context: "공동 연구·개발 프로토타입"
description: "화면 이해와 언어 모델 추론을 결합한 안드로이드용 모바일 GUI 에이전트와, 실행이 실패하는 원인에 대한 분석을 소개합니다."
---
<section id="tldr" class="rsec lead" markdown="1">
화면을 이해하고 언어 모델로 추론해 안드로이드에서 작업을 수행하는 모바일 GUI 에이전트를 함께 연구했습니다. 저는 실행이 어디서 실패하는지 진단하고, 동작을 화면에 정확히 연결하는 방법(action grounding)과 성능을 안정적으로 평가하는 방법을 개발하는 데 집중했습니다.
</section>

<section id="problem" class="rsec" markdown="1">
## 에이전트가 실패하는 지점

모바일 GUI 에이전트는 무엇을 해야 하는지 알면서도 정작 올바른 동작을 하지 못할 때가 많습니다. 엉뚱한 버튼을 반복해서 누르거나, 실행 환경과 맞지 않는 방향으로 스와이프하거나, 실패한 동작을 성공했다고 판단하기도 합니다. 이렇게 되면 작업을 제대로 이해하고도 재계획만 길게 반복하게 될 수 있습니다.
</section>

<section id="approach" class="rsec" markdown="1">
## 살펴본 방법

화면 파싱, 광학 문자 인식(OCR), LLM 기반 계획과 실행을 결합해 모바일 작업을 더 안정적으로 자동화하는 방법을 연구했습니다. 화면을 표현하는 방식과 에이전트에 피드백을 주는 방식을 여러 가지로 바꿔 가며 평가했습니다. 모델만 키우면 문제가 모두 풀린다고 가정하지 않고, 실패의 원인이 화면 인식, action grounding, 결과 확인 중 어디에 있는지 가려내고자 했습니다.
</section>

<section id="part" class="rsec" markdown="1">
## 맡은 일

저는 AndroidWorld 평가 파이프라인을 다루며 실행 실패와 재계획 실패를 분석하고, 화면 파싱과 동작 실행 구성을 비교하고, 벤치마크 결과를 집계했습니다. 작업별 결과와 소요 시간을 기록하고 실패한 실행 과정을 살펴봤으며, 에이전트가 화면 정보와 동작 방향을 해석하는 방식을 바꿔 가며 시험했습니다.
</section>
