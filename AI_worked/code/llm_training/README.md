# 네 LLM 학습 자료의 구간 예측

코드와 결과는 RegMix 64개, Apple DCLM 33개, Apple C4 44개, Gadre 86개의 고유 테스트 설정을 비교한다. RegMix는 64개 안에서 학습하는 설정 하나만 남겼다. 원자료의 관측 단위, 점예측기 및 목표변수는 직전 실험과 같다. 서로 다른 논문의 표본을 섞지 않았다.

## 재현

Python 3.12와 requirements.txt에 기록된 버전을 사용했다. 파일을 푼 뒤 다음을 실행한다.

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B run.py
python summarize.py
```

첫 스크립트는 점예측기와 구간을 재계산하고 결과표도 만든다. 두 번째 명령만 실행하면 저장된 구간에서 표를 다시 만든다. 새로 작성한 run.py와 summarize.py가 자료 분리, 실행, 검증 및 요약을 담당한다. authors/benchmarks/regression_benchmark_20_trials.py의 저자 함수 fit_locally_weighted_tree, fit_cqr_tree와 authors/conformal_tree/_utils/fast_dyadic.py의 DyadicSummaryCache, conformal_threshold를 원본 그대로 사용했다. 원본의 다른 데이터용 조정값은 사용하지 않았다. 이전 AI 실험의 m=10, α=0.10, q=d, 고정된 트리 학습 표본 크기에 따른 최대 잎 수 규칙을 유지했다.

## 설계

- RegMix의 점예측기는 Ridge(alpha=1)이고 17개 학습 데이터 혼합비로 13개 과제의 기존 Avg를 예측한다. 매번 19개로 적합하고 44개로 CP를 수행한 뒤 한 점을 평가했다. 저자의 Pile-CC 손실 회귀와 다른 연구용 점예측기다.
- Apple DCLM은 148개 설정 중 TPR 160 또는 연산량 6 × 10²¹ FLOPs 초과인 33개를 남겼다. 나머지 115개로 식 (4)를 10과제 원점수 평균에 재적합했다. 부록의 반올림된 파라미터 수, SciPy의 최적화와 81개 초기값을 썼다. 33개 중 32개로 CP를 수행하고 한 점을 평가했다.
- Apple C4는 동일한 10과제 원점수 평균을 사용한다. 44개 중 13개로 Apple 식 (2)를 적합하고 30개로 CP를 수행한 뒤 한 점을 평가했다. 두 Apple 자료의 Y는 연구용으로 집계한 7개 acc와 3개 exact match의 평균이다.
- Gadre는 저자 코드 fit_ds의 avg 옵션으로 각 말뭉치에서 지정된 6개로 예측식을 적합하고 해당 말뭉치에만 적용했다. 총 104개 중 적합에 쓰지 않은 86개를 모았다. 46과제 평균 정확도를 대상으로 85개로 CP를 수행한 뒤 한 점을 평가했다.
- 모든 고유 설정이 테스트를 한 번씩 맡고, 각 테스트마다 20회에 걸쳐 동일한 보정 풀에서 CART 50:50, LW, CQR이 똑같은 보조 학습 행과 보정 행을 사용했다. 보조 학습 수는 n의 절반을 내림한 값이다. RegMix와 C4는 반복별로 점예측기 학습 표본도 다시 뽑았다. DCLM과 Gadre에서 고정된 Split CP와 CT의 결과는 비교 행을 맞추기 위해 20회 기재했다. 이 반복은 독립적인 학습 설정 수를 늘리지 않는다. 새 설계에 대한 iid 가정이나 최악 조건부 커버리지는 실증 평균에서 추론할 수 없다.

## 방법

- Split CP는 전체 CP 표본에서 절대잔차를 보정한다. CT는 점수를 감춘 테스트 X를 개수에 포함한 dyadic range tree다. 깊이 한도 8, η=0.05, 전체 입력변수를 사용한다. CT는 보정 풀 전체에서 잎별로 보정한다.
- CART50, LW, CQR의 분할 학습 자료 수는 RegMix 22, DCLM 16, C4 15, Gadre 42개이고 나머지 보정용 표본 수는 각각 22, 16, 15, 43개다. 모든 트리의 최대 잎 수는 max(2, floor(트리 학습 표본 수 / 10))이고 최소 잎 크기는 10이다. 별도 튜닝이 없다.
- CART50은 절대잔차를 대상으로 트리를 적합해 같은 잎에서 보정한다. 해당 잎에 보정 점수가 9개 미만일 때는 보정용 절반 전체에서 계산한 분위수를 썼다. 기존 방식과 같다. 이 대체 규칙은 잎별 커버리지를 보장하지 않는다.
- LW는 보조 트리로 절대잔차 평균을 추정하고 최솟값을 1e-8로 제한한다. 잔차를 이 값으로 나눈 점수를 보정한 후 테스트 위치에서 다시 곱한다.
- 본 비교의 CQR은 저자 코드대로 Y에 회귀 트리를 학습하고 각 잎에서 경험적 5%, 95% 분위수(선형 보간)를 구한다. 보정 점수는 max(하한 − Y, Y − 상한)이다. 이 방법은 독립적인 점예측기 f를 사용하지 않는다. 나머지 네 방법이 이용한 f의 학습 행은 비교 대상에서 동일하게 제외했다.
- 보정 점수 k개의 오름차순 ceil(0.9 × (k+1))번째 값을 썼다. 0–100 척도에서 구간을 자르지 않았다. ISL = 길이 + 20 × 관측값과 구간 사이의 거리다. PB는 같은 테스트에서 전체 Split CP보다 짧은 구간의 비율이다. 동률은 분모에만 남겼다. 저자 benchmark의 metrics 함수는 ≤를 사용하므로 이 실험의 엄격한 PB 기준에 맞춰 직접 계산했다. 부동소수점 반올림만 다른 길이는 동률로 처리했다.
- results/summary.csv는 본 비교표다. Δ ISL과 Δ width는 Split CP 기준이고, CT_vs_method_ISL_pct = 100 × (CT 평균 ISL / 해당 방법 평균 ISL − 1)이다. PB_pct 등 *_pct는 0–100 척도, by_id와 by_rep의 shorter, covered는 0–1 척도다. intervals.csv.gz에 개별 예측과 성능을 기록했다. splits.csv.gz에 50:50 분할에 사용한 ID, fit_split과 internal_splits 파일에 점예측기 적합 자료가 있다.

## 검산과 보충 분석

python verify.py는 저장된 분할을 읽어 LW 및 CQR을 잎별로 다시 계산하고 본 비교표의 개별 하한과 상한에 대조한다. 별도 진단으로 같은 f를 CQR에도 제공했을 때의 결과를 results/offset_summary.csv, offset_check.csv.gz에 저장한다. 이때 Y − f(X)의 분위수를 추정하고 구간의 두 끝점에 f(X)를 더해 원래 Y 척도에서 평가한다. 이 진단은 주 비교표에 들어가지 않는다. offset_summary의 width, covered, isl, shorter는 이 진단의 평균 길이, 커버리지, ISL, PB다. covered와 shorter는 0–1 척도다. raw_cqr 열은 본 비교의 직접 CQR 결과다.

## 출처

- RegMix [논문](https://arxiv.org/pdf/2407.01492)과 [데이터](https://github.com/sail-sg/regmix)
- Apple [논문](https://arxiv.org/pdf/2512.08894)과 [데이터 및 적합 코드](https://github.com/apple-aiml-research/ml-scaling-downstream-metrics)
- Gadre [논문](https://arxiv.org/pdf/2403.08540)과 [데이터 및 적합 코드](https://github.com/mlfoundations/scaling)
- Conformal Tree 연구팀의 R1_comment1/authors_code에 포함된 회귀 벤치마크 및 트리 구현. 원본 라이선스는 authors에 있다.
