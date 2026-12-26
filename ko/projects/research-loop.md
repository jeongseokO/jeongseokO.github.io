---
layout: research
lang: ko
ref: research-loop
permalink: /ko/projects/research-loop/
locale: ko_KR
title: Research Loop
period: "2026 – 현재"
context: "개인 개발 프로젝트"
description: "Research Loop는 질문, 논문, 실험, 결과, 의사결정을 한곳에서 관리하는 AI 연구 워크스페이스입니다."
---
<section id="tldr" class="rsec lead" markdown="1">
Research Loop는 제가 직접 설계하고 개발하는 AI 연구 워크스페이스입니다. 질문, 논문, 실험, 결과, 의사결정을 한곳에 모으고 AI 에이전트와 연결해, 한동안 손을 놓았던 연구로 돌아와도 맥락을 잃지 않고 이어 갈 수 있습니다. [airesearchloop.com](https://airesearchloop.com/)에서 웹으로 쓸 수 있습니다.
</section>

<section id="why" class="rsec" markdown="1">
## 만들게 된 이유

질문은 가설이 되고, 가설은 실험을 거치며 바뀝니다. 그 과정에서 나온 근거는 노트와 채팅 기록, 문서, 코드에 흩어지기 쉽습니다. 여러 사람과 AI 에이전트가 오랫동안 함께 일하는 프로젝트라면 흐름을 따라가기가 더 어렵습니다.

앱의 첫 화면에는 "지난주에 왜 헤드를 8개로 정했지?" 같은 질문이 나옵니다. 답은 대개 어딘가에 있습니다. 다만 일부는 논문의 표에, 일부는 실험 기록에, 나머지는 회의나 AI와의 대화에 나뉘어 있습니다. 이 조각들이 이어진 채로 남아 나중에도 판단의 과정을 따라갈 수 있도록 Research Loop를 만들기 시작했습니다.
</section>

<section id="design" class="rsec" markdown="1">
## 설계할 때 정한 원칙

멈췄던 연구로 돌아오면 보통 지난주에 합의한 조건을 열어 보고, 예상과 달랐던 결과의 원본을 확인하고, 그 근거를 다음 실험에 붙입니다. 이때 자료가 어디에서 왔는지, 누구의 것인지, 무엇이 저장됐는지가 분명해야 합니다. 그래서 네 가지를 원칙으로 삼았습니다.

- 자료는 내가 둔 자리에 남습니다. 검색과 태그, 필터는 같은 자료를 찾는 다른 길이고, AI가 자료를 어떻게 해석하든 원본의 위치는 바뀌지 않습니다.
- 결과에서 근거로 돌아갈 수 있습니다. 대화의 출처, 노트의 인용, 보드의 카드, 할 일에서 모두 원본을 엽니다. 출처가 없으면 없다고 표시합니다.
- 동작이 어디까지 영향을 주는지 보여 줍니다. 보드에서 카드를 빼는 것과 페이지를 옮기는 것, 공유를 끝내는 것은 결과가 다르므로 이름에서부터 구분합니다.
- 결정은 일을 요청한 사람이 합니다. AI의 제안은 고치거나 거절할 수 있고, 읽기와 편집, 공유는 권한을 따로 둡니다.
</section>

<section id="features" class="rsec" markdown="1">
## 할 수 있는 일

<figure class="figure">
  <div class="figure__scroll" tabindex="0" role="region" aria-label="Research Loop 보드 화면">
    <img src="{{ '/assets/img/research-loop-space.webp' | relative_url }}" alt="Research Loop의 스페이스 보드. 긴 문장에서도 헤드 8개와 16개가 비슷할지 묻는 메모가 실험 결과 표와 이어져 있고, 옆에 분석 카드 두 장과 질문 카드 한 장이 있다." width="720" height="520" loading="lazy">
  </div>
  <figcaption>데모 프로젝트의 스페이스 보드입니다. 긴 문장에서도 헤드 8개와 16개의 점수가 비슷할지 묻는 메모를 번역 점수가 정리된 실험 기록과 연결했습니다.</figcaption>
</figure>

- 질문, 논문, 실험, 분석, 회의록을 서로 연결된 페이지로 쓰고, 폴더는 직접 정리합니다. 페이지에는 표와 수식, 데이터로 그린 그래프, 한 단계씩 넘겨 보는 도해를 넣을 수 있습니다.
- 화면을 둘로 나눠 논문 옆에 노트나 실험을 열어 둘 수 있습니다. 프로젝트를 오가도 읽던 위치가 남습니다.
- 스페이스는 자료와 메모, 손글씨를 연결하는 공동 보드입니다. 회의 모드에서는 안건과 메모, 결정, 다음 할 일을 한곳에 남깁니다.
- 할 일마다 담당자와 기한, 관련 자료를 붙입니다. 일지에는 그날 누가 무엇을 저장했는지가 모입니다.
- 리포트는 연구 질문마다 지금까지의 답과 그 근거를 먼저 보여 줍니다. 슬라이드는 앱에서 편집하고 PowerPoint 파일로 내보낼 수 있습니다.
</section>

<section id="agents" class="rsec" markdown="1">
## AI 에이전트와 함께 쓰기

<figure class="figure">
  <div class="figure__scroll" tabindex="0" role="region" aria-label="Research Loop의 AI 대화 화면">
    <img src="{{ '/assets/img/research-loop-ai.webp' | relative_url }}" alt="Research Loop의 대화 화면. 헤드가 8개와 16개일 때 무엇이 달라지는지 묻자, 에이전트가 둘 다 25.8 BLEU이고 헤드 하나의 너비는 64차원에서 32차원으로 준다고 답하며 작은 도해와 Vaswani et al. (2017) 표 3 출처를 붙였다." width="720" height="520" loading="lazy">
  </div>
  <figcaption>데모 프로젝트의 대화 예시입니다. 답변에 근거로 삼은 표를 밝히고, 답변은 노트로 저장할 수 있습니다.</figcaption>
</figure>

Research Loop는 Model Context Protocol(MCP)로 Claude, Claude Code, Codex, ChatGPT, Gemini CLI와 연결됩니다. 에이전트는 팀이 쓰는 것과 같은 기록을 읽고 씁니다. 연결 방법은 [연결 안내](https://airesearchloop.com/guide/ai/ko)에 프로그램별로 정리했습니다.

에이전트가 할 수 있는 일은 연결한 사람의 권한과 프로젝트에서의 역할, 그 에이전트에게 승인된 범위를 넘지 않습니다. 검토 요청으로 보낸 수정은 프로젝트 구성원이 승인해야 반영되고, 기록에는 어떤 AI가 누구를 위해 썼는지가 남습니다.

웹이나 휴대폰에서 보낸 질문을 내 컴퓨터에서 실행 중인 에이전트가 받아 답하게 할 수도 있습니다. 이미 쓰고 있는 구독으로 답하고, 승인이 필요한 명령은 미리 등록한 기기에서 승인합니다.

프로젝트의 글을 에이전트가 쓰는 일이 많아져서, 서버가 글쓰기 지침도 함께 제공합니다. 근거만큼만 주장하고, 실행 횟수가 적으면 실행별 값을 보여 주고, 추측은 추측이라고 밝히게 하는 내용입니다.
</section>

<section id="built" class="rsec" markdown="1">
## 만든 방식

웹 앱과 데이터베이스, MCP 서버, AI 프로그램용 플러그인을 설계하고 개발합니다. 앱은 TypeScript로 작성했고, 계정과 데이터는 Supabase, 호스팅은 Cloudflare Workers를 씁니다. 변경 내용은 지우지 않고 차례로 쌓아 저장하기 때문에 누가 언제 무엇을 바꿨는지 보여 줄 수 있습니다. 화면은 한국어, 영어, 일본어, 프랑스어로 볼 수 있고 휴대폰에서도 쓸 수 있습니다.
</section>

<section id="references" class="rsec" markdown="1">
## 설계에 참고한 자료

- Schnell, [Ten Simple Rules for a Computational Biologist's Laboratory Notebook](https://doi.org/10.1371/journal.pcbi.1004385) (2015): 기록은 일어난 순서대로 두고, 읽는 사람을 위한 순서는 따로 마련하기
- Sandve et al., [Ten Simple Rules for Reproducible Computational Research](https://doi.org/10.1371/journal.pcbi.1003285) (2013): 관찰한 값과 가정, 판단을 구분해 남기기
- Iqbal and Horvitz, [Disruption and Recovery of Computing Tasks](https://doi.org/10.1145/1240624.1240730) (2007): 중단된 작업으로 돌아오기
- Amershi et al., [Guidelines for Human-AI Interaction](https://doi.org/10.1145/3290605.3300233) (2019): 제안이 무엇에 영향을 주는지 보여 주고, 쉽게 거절할 수 있게 하기
- Buçinca et al., [To Trust or to Think](https://doi.org/10.1145/3449287) (2021): AI의 답을 멈춰 서서 확인하게 하는 것이 언제 도움이 되는지
- Larkin and Simon, [Why a Diagram is (Sometimes) Worth Ten Thousand Words](https://doi.org/10.1111/j.1551-6708.1987.tb00863.x) (1987): 글보다 도해가 추론을 쉽게 하는 경우
- Lipton and Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341)와 Agarwal et al., [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264): 글쓰기 지침
</section>
