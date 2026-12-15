# 가져온 파일

`green_split.py`는 시흥 교통신호 프로젝트(sisilji_traffic)의 `system/backend/engine/green_split.py`를 고치지 않고 복사한 것이다.

- 작성자: hyeokju1313(이 과제 제출자 본인). 팀 프로젝트에서 본인이 기여한 부분이고, 교수님이 재사용을 허락하셨다(2026-11-27 구두).
- 원본 마지막 커밋: 1a7138b 2026-11-21 hyeokju1313
- SHA-256(복사본과 원본이 같아야 한다):

```
e7d8f786cdf24c1bc36e65f09c9b6ef20f13d31c153949ba49795e43d295cb30  /Users/hyeokju1313/Desktop/2026-2/DLFramework/기말프로젝트/code/sigrl/green_split.py
e7d8f786cdf24c1bc36e65f09c9b6ef20f13d31c153949ba49795e43d295cb30  /Users/hyeokju1313/Desktop/sisilji_traffic/system/backend/engine/green_split.py
```

이 과제에서는 산식 배분(기술설계서 6장)을 강화학습과 비교하는 기준선으로만 쓴다. 산식에 맞춰 교차로를 연결하는 코드는 `controllers.py`의 `FormulaController`다.

2026-11-28 산식 보정(개선기록 7회차)도 이 파일은 고치지 않았다. 좌회전 차로가 넘칠 때 측정값을 이동류에 붙이는 방식(`spill_mode`)과 계수(alpha, beta)는 `FormulaController`에서 바꾼다. 시흥 프로젝트 원본 저장소도 건드리지 않았다.
