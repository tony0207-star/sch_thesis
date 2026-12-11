# sch_thesis · 급등종목의 급락 조기 탐지

미국 주식의 장중 급등 이후, 이미 완료된 1분봉으로 향후 10분 안의 급락 위험을 평가하는 연구의 **실험 코드**입니다. 연구 질문은 급락 전에 관측한 변화가 다른 기간에도 반복되는지, 당시 알 수 있었던 시장 정보로 경보를 낼 수 있는지입니다.

## 실험의 흐름

| 단계 | 주요 구현 | 방법 |
|---|---|---|
| 종목과 급등일 선별 | [종목 선정 설정](configs/data/research_scope.toml), [분봉 선별](src/surge_crash_detection/event_detection/flat_screening.py) | 종목의 유효기간을 적용하고, 거래일의 분할 조정 전일종가 대비 50% 이상 오른 시점을 찾습니다. |
| 급락 라벨 | [위험집합](src/surge_crash_detection/labeling/realtime.py), [관측창 민감도](src/surge_crash_detection/labeling/sensitivity.py) | 예측 당시까지의 고점을 고정합니다. 실제 폐장 전 10분 이내에 30% 하락선에 도달하면 양성입니다. 관측이 불완전한 음성 후보는 미확정으로 처리합니다. |
| 전조 분석 | [사례·대조 매칭](scripts/analyze_precrash_patterns.py), [하위집단 검증](scripts/run_final_deep_research.py) | 시간대와 가격 상태가 유사한 사례를 짝짓고, 원 학습 구간에서 찾은 지표의 방향과 크기를 원 검증 구간에서 다시 평가합니다. |
| 특징과 모형 | [완료된 분봉의 특징 계산](scripts/build_online_features.py), [표 형태 모형 학습](scripts/train_evaluate_running_high_models.py), [시계열 모형](src/surge_crash_detection/research/sequence_models.py) | 수익률·변동성과 거래활동을 계산하고, 트리 모형과 누락된 분봉을 마스크로 표시하는 시계열 모형을 비교합니다. |
| 경보 평가 | [보정 및 평가 함수](scripts/run_final_model_selection.py) | 과거 구간에서 임계값을 정한 뒤 이후 구간에서 평가합니다. 예측 시점의 점수 순위와 종목·거래일별 탐지 및 오경보를 구분합니다. |

## 실행

Python 3.12 환경에서 저장소 루트의 다음 명령으로 테스트할 수 있습니다.

```bash
python -m pip install -e ".[validation,modeling,research,dev]"
python -m pytest -q
```

공개 테스트는 작은 예제 입력으로 시간창, 미래 정보 사용 여부, 경보 집계를 검증합니다. 연구 기간 전체의 처리·학습에는 사용 권한이 있는 로컬 시세 및 중간 파일이 필요합니다. 공급자 데이터, 실제 종목별 계산값·모형 점수, 실험 결과표·그림 및 학습된 가중치는 배포하지 않습니다. [데이터 제공사 재배포 안내](https://massive.com/knowledge-base/article/how-can-i-redistribute-massives-market-data)

