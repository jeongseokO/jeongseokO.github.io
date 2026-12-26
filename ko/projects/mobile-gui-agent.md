---
layout: research
lang: ko
ref: mobile-gui-agent
permalink: /ko/projects/mobile-gui-agent/
locale: ko_KR
title: Mobile GUI Agent
period: "2026"
context: "세 명이 함께한 연구·개발 프로토타입"
description: "작은 온디바이스 모델로 안드로이드 GUI 에이전트를 돌리기 위한 연구: 68M 파라미터 화면 파서, LLM 하나로 줄인 구조, 클라우드 에이전트의 경험 재사용을 AndroidWorld에서 평가했습니다."
---
<section id="tldr" class="rsec lead" markdown="1">
안드로이드 GUI 에이전트를 휴대폰 안에서 돌리는 방법을 연구했습니다. 그렇게 하면 화면을 외부로 보내지 않아도 되고, 단계마다 클라우드 모델을 부르는 비용도 들지 않습니다. 기기와 클라우드가 일을 나눠 맡는 프레임워크인 EcoAgent에서 출발해, 작은 온디바이스 모델을 쓰면 왜 실패하는지 찾고 그 원인을 세 가지 방법으로 다뤘습니다. AndroidWorld의 과제 116개로 평가했을 때, 저희가 만든 화면 파서에 클라우드 LLM 하나를 붙인 에이전트는 42개를 풀었습니다. 저희가 돌려 본 EcoAgent 구성 중 가장 좋은 결과는 29개였습니다. 과제당 시간은 77%, 로컬 GPU 메모리는 83% 줄었습니다.
</section>

<section id="problem" class="rsec" markdown="1">
## 기존 방식이 실패한 이유

EcoAgent는 단계마다 모델 세 개를 씁니다. 클라우드의 planner가 계획을 세우면 기기의 executor가 화면을 조작하고, observer가 결과를 확인해 실패한 단계는 다시 계획하게 합니다. 모든 역할을 GPT-6-luna에 맡겼을 때는 116개 중 25개를 풀었습니다. 실행과 확인을 2B 비전-언어 모델(ShowUI-2B, Qwen2-VL-2B)로 옮기자 9개로 줄었고, planner를 더 강한 모델로 바꿔도 그대로였습니다.

로그를 보니 문제는 기기 쪽에 있었습니다. Executor는 잘못된 동작을 되풀이했고, 에피소드의 92%가 반복 한도를 다 쓰고 끝났습니다. 과제 56개를 뽑아 살펴보니 observer가 단계의 95%를 성공으로 판정해, 재계획이 거의 시작되지 않았습니다. 출력 형식을 제한하고 더 큰 온디바이스 모델(UI-TARS-1.5-7B, Qwen3-VL-8B)을 써도 29개가 최고였습니다. 이때 과제당 525초가 걸렸고 로컬 GPU 메모리는 24.5&nbsp;GB가 필요했습니다.
</section>

<section id="parser" class="rsec" markdown="1">
## 화면 파서

Mobile Screen Parser(MSP)는 스크린샷 한 장을 화면 요소 목록으로 바꿉니다. 요소마다 종류, 위치, 텍스트, 아이콘 이름, 켜짐/꺼짐 상태가 붙습니다. 저희가 미세조정한 YOLO11-L 검출기(ScreenParser)와 PP-OCRv5, 병합 규칙으로 이루어져 있고, 파라미터는 모두 합쳐 약 68M개입니다. 학습용 화면 6,616장은 에뮬레이터를 무작위로 탐색해 모았습니다. 레이블은 접근성 트리와 OCR 결과를 맞춰 보고 실제로 화면에 보이는 요소만 남기는 방식으로 자동 생성했습니다.

<div class="table-scroll" tabindex="0" role="region" aria-label="화면 파싱 결과" markdown="1">

| 시스템 | Typed F1, 일반 앱 | Typed F1, 추가 앱 | 화면당 시간 |
|---|---:|---:|---:|
| MSP | 0.902 | 0.928 | 0.25초 |
| Qwen3-VL-2B, 같은 데이터로 미세조정 | 0.823 | 0.847 | 7.8초 |
| Qwen3-VL-2B, zero-shot | 0.130 | 0.135 | 10.9초 |
| OmniParser v2, zero-shot | 0.118 | 0.250 | 기록 없음 |

</div>

Typed F1은 요소의 위치가 정답과 겹치고(IoU 0.5 이상) 종류까지 맞아야 정답으로 셉니다. 평가에는 학습에 쓰지 않은 화면을 썼습니다. 일반 앱 23개에서 150장, 첫 모델이 약했던 앱 세 개를 추가해 61장입니다. Qwen3-VL의 시간은 서로 다른 GPU에서 여러 요청을 동시에 처리하며 잰 중앙값이라, 속도 차이는 대략적인 값입니다.
</section>

<section id="pipeline" class="rsec" markdown="1">
## LLM 하나로 줄인 구조

Planner, executor, observer를 LLM 하나로 바꿨습니다. LLM은 목표와 최근 동작, 파싱한 화면 요소를 읽고 요소의 ID를 고릅니다. 그러면 코드가 그 요소를 탭합니다.

<div class="table-scroll" tabindex="0" role="region" aria-label="구조별 AndroidWorld 결과" markdown="1">

| 시스템 | 푼 과제 (116개 중) | 과제당 시간 | 로컬 GPU 메모리 |
|---|---:|---:|---:|
| EcoAgent, 모든 역할에 GPT-6-luna | 25 | 257초 | 로컬 모델 없음 |
| EcoAgent, GPT-6-luna와 7B·8B 온디바이스 모델 | 29 | 525초 | 24.5 GB |
| MSP와 GPT-6-luna | 42 | 123초 | 4.1 GB |
| MSP와 Qwen3-8B, 전부 로컬 | 12 | 기록 없음 | 기록 없음 |

</div>

29개를 푼 구성보다 더 푼 13개 중 10개는 화면에서 정보를 찾아 답하는 과제입니다. 이전 구성은 이런 과제 25개를 하나도 풀지 못했습니다. 다만 이 비교에서는 파서뿐 아니라 제어 방식과 동작 규칙도 함께 바뀌었습니다. 파서의 효과만 보려고 같은 에이전트에서 MSP를 OmniParser로 바꿔 다시 돌렸더니, 푼 과제가 37개에서 27개로 줄었습니다. 과제마다 한 번씩만 돌린 결과라 차이를 확정하기에는 부족합니다(exact McNemar p = 0.064).

GPT-6-luna에 스크린샷도 함께 보여 주었을 때는 51개를 풀었고, 과제당 103초가 걸렸습니다. 시드와 동작 인터페이스가 달라서 42개와 바로 비교할 수 있는 결과는 아닙니다.
</section>

<section id="experience" class="rsec" markdown="1">
## 클라우드 에이전트의 경험 재사용

GPT-6.1-terra로 만든 클라우드 에이전트가 AndroidWorld 과제를 풀며 모은 단계 기록 3,628개와 검증된 경로 67개(대부분 앱 열기)를 로컬 Qwen3-VL 모델에 옮겼습니다. 모델은 따로 학습시키지 않았습니다. 그대로 옮겼을 때는 도움이 되지 않았습니다. 로컬 모델이 이 기록이 전제하는 인터페이스를 지키지 못했기 때문입니다. 예를 들어 픽셀 좌표가 필요한 곳에 0–1000 격자 좌표로 답하거나, 긴 ID를 잘못 옮겨 적었습니다. Contract-First Implantation(CFI)은 모델마다 이런 차이를 먼저 검사하고, 작은 어댑터로 고친 다음 기록을 쓰게 합니다.

<div class="table-scroll" tabindex="0" role="region" aria-label="클라우드 에이전트 경험 재사용 결과" markdown="1">

| 로컬 모델 | 모델만 | 기록을 그대로 사용 | CFI 적용 |
|---|---:|---:|---:|
| Qwen3-VL-8B | 11 | 9 | 40 |
| Qwen3-VL-32B | 18 | 16 | 45 |

</div>

숫자는 116개 중 푼 과제 수입니다. 어댑터는 같은 과제에서 나온 실패를 보며 만들었기 때문에 개발 단계의 결과입니다. 새로운 시드로 따로 확인했을 때도 향상은 유지됐습니다. 반면 스크린샷을 함께 보는 클라우드 에이전트에서는 51개에서 52개로 거의 차이가 없었고, 시간은 47% 더 걸렸습니다.
</section>

<section id="tools" class="rsec" markdown="1">
## 사용한 모델과 도구

<div class="table-scroll" tabindex="0" role="region" aria-label="사용한 모델과 도구" markdown="1">

| 역할 | 사용한 것 |
|---|---|
| 벤치마크와 비교 기준 | AndroidWorld, EcoAgent |
| 클라우드 LLM | GPT-6-luna, GPT-6.1-terra |
| 로컬 모델 | ShowUI-2B, UI-TARS (2B, 1.5-7B), Qwen2-VL-2B, Qwen3-VL (2B, 8B, 32B), Qwen3-8B |
| 화면 파싱 | YOLO11-L (ScreenParser), PP-OCRv5, 비교용 OmniParser |
| 서빙 | vLLM, 32B 모델에는 AWQ 양자화 |

</div>
</section>

<section id="limits" class="rsec" markdown="1">
## 한계

에이전트 결과는 모두 시드 하나로 과제마다 한 번씩 돌린 것입니다. MSP는 에피소드는 다르지만 AndroidWorld에 나오는 앱으로 학습했고, 처음 보는 앱에서는 typed F1이 0.5 정도로 떨어집니다. 클라우드 에이전트의 기록도 AndroidWorld 과제 템플릿에서 모은 것이라, 다른 과제에서도 통할지는 이 결과만으로 알 수 없습니다. 세 방법을 합쳐 전부 로컬로 돌리는 에이전트는 아직 평가하지 않았습니다.
</section>

<section id="part" class="rsec" markdown="1">
## 맡은 일

저는 AndroidWorld 평가 파이프라인을 다루며 실행 실패와 재계획 실패를 분석하고, 화면 파싱과 동작 실행 구성을 비교하고, 벤치마크 결과를 집계했습니다. 작업별 결과와 소요 시간을 기록하고 실패한 실행 과정을 살펴봤으며, 에이전트가 화면 정보와 동작 방향을 해석하는 방식을 바꿔 가며 시험했습니다.
</section>

<section id="references" class="rsec" markdown="1">
## 참고 문헌

- Rawles et al., [AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents](https://arxiv.org/abs/2405.14573)
- Yi et al., [EcoAgent: An Efficient Device-Cloud Collaborative Multi-Agent Framework for Mobile Automation](https://arxiv.org/abs/2505.05440)
- Gurbuz et al., [ScreenParse: Moving Beyond Sparse Grounding with Complete Screen Parsing Supervision](https://arxiv.org/abs/2602.14276)
- Lu et al., [OmniParser for Pure Vision Based GUI Agent](https://arxiv.org/abs/2408.00203)
- Cui et al., [PaddleOCR 3.0 Technical Report](https://arxiv.org/abs/2507.05595)
- Bai et al., [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)
- Lin et al., [ShowUI: One Vision-Language-Action Model for GUI Visual Agent](https://arxiv.org/abs/2411.17465)
- Qin et al., [UI-TARS: Pioneering Automated GUI Interaction with Native Agents](https://arxiv.org/abs/2501.12326)
</section>
