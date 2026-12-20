# Titanic Survival Prediction: From Logistic Regression to Stacking Ensemble

타이타닉(Titanic) 생존자 예측 데이터셋(`seaborn.load_dataset('titanic')`)을 활용한 3단계 실험 프로젝트입니다.

| 단계 | 주제 | 피처 수 | 최고 검증 정확도 |
| :--- | :--- | :---: | :---: |
| **Part 1** | 로지스틱 회귀 직접 구현(NumPy) vs. Scikit-learn | 6개 | `0.8045` |
| **Part 2** | 누수 방지 전처리 · 피처 엔지니어링 · 앙상블/Voting 전략 비교 | 13개 | `0.8380` |
| **Part 3** | Stacking · Blending · 다단계 스태킹 · 메타 모델 가중치 해석 | 13개 | `0.8101` ~ `0.8212` |

Part 1에서 로지스틱 회귀의 학습 원리와 표준화의 효과를 확인한 뒤, Part 2에서 **전처리·피처 엔지니어링 방식을 개선**하고 앙상블 모델로 확장했습니다. Part 3에서는 Part 2의 전처리를 그대로 사용해 **Stacking 앙상블**을 구현하고 Part 2의 최고 성능 Voting과 비교했습니다. Part 1과 Part 2의 전처리 차이는 [Part 1 → Part 2 변경 사항](#part-1--part-2-변경-사항)에 정리했습니다.

---

## 공통 설정

* **데이터셋:** Seaborn 내장 `titanic` 데이터셋 (총 891개 샘플)
* **타겟 변수 ($y$):** `survived` (`0` = 사망, `1` = 생존)
* **데이터 분할:** 학습 80% (`712`개) / 검증 20% (`179`개), `stratify=y`, `random_state=42`
* **개발 환경:** Google Colab (Python 3)
* **주요 라이브러리:** `numpy`, `pandas`, `seaborn`, `matplotlib`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `catboost`

---

# Part 1. Logistic Regression

**로지스틱 회귀(Logistic Regression) 모델을 NumPy로 직접 구현(From Scratch)**하고, 데이터 전처리(표준화) 유무에 따른 성능 변화 및 `scikit-learn` 내장 모델과의 결과를 비교 분석했습니다.

## 1.1 목표

1. 시그모이드(Sigmoid) 함수, 이진 교차 엔트로피(Binary Cross-Entropy) 손실 함수, 경사 하강법(Gradient Descent)을 직접 구현하여 로지스틱 회귀의 학습 메커니즘 이해
2. 피처 스케일링(Standardization) 적용 전·후의 손실 수렴 안정성 및 검증 정확도(Validation Accuracy) 비교
3. 직접 구현한 모델과 `sklearn.linear_model.LogisticRegression`의 성능 정합성 검증

## 1.2 데이터 전처리

1. **피처 선택:** `pclass` (객실 등급), `sex` (성별), `age` (나이), `sibsp` (형제/배우자 수), `parch` (부모/자녀 수), `fare` (운임) — 총 6개 변수
2. **결측치 처리 및 인코딩**
   * `age` 결측치: 전체 데이터 중앙값(`median`)으로 대체 (`df['age'].fillna(df['age'].median())`)
   * `sex` 범주형 인코딩: `{'male': 0, 'female': 1}` 매핑
3. **표준화 (Z-score Scaling):** 학습 데이터(`x_train`)의 평균과 표준편차만을 사용하여 학습 및 검증 데이터 변환

$$x_{\text{scaled}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

## 1.3 모델 구현

### 핵심 수식

* **선형 결합:** $z = Xw + b$
* **시그모이드 활성화 함수:**

$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

* **이진 교차 엔트로피 손실 함수:**

$$\mathcal{L}(y, \hat{y}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i + \epsilon) + (1 - y_i) \log(1 - \hat{y}_i + \epsilon) \right] \quad (\epsilon = 10^{-15})$$

* **경사 하강법 파라미터 업데이트:**

$$dw = \frac{1}{N} X^T (\hat{y} - y), \quad db = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)$$

$$w \leftarrow w - \eta \cdot dw, \quad b \leftarrow b - \eta \cdot db$$

### 하이퍼파라미터

* **가중치 초기화:** $w = \mathbf{0} \in \mathbb{R}^6$, $b = 0.0$
* **학습률 ($\eta$):** `0.1`
* **에포크 (Epochs):** `1000`
* **분류 임계값 (Threshold):** `0.5` ($\hat{y} \ge 0.5 \rightarrow 1$, 그 외 $0$)

## 1.4 실험 결과

### 전처리(표준화) 유무 및 구현 방식별 검증 성능

| 모델 구분 | 데이터 스케일링 | 검증 정확도 (Accuracy) | 비고 |
| :--- | :---: | :---: | :--- |
| **직접 구현 (NumPy)** | **적용 (Standardized)** | **0.8045** (80.45%) | 손실 함수가 `0.6931` → `0.4397`로 안정적 수렴 |
| **직접 구현 (NumPy)** | 미적용 (Raw) | 0.6480 (64.80%) | 피처 스케일 차이로 인한 기울기 진동 및 발산 |
| **Scikit-learn 내장 모델** | 적용 (Standardized) | **0.8045** (80.45%) | 직접 구현 모델과 소수점 4자리까지 동일한 정확도 달성 |
| **Scikit-learn 내장 모델** | 미적용 (Raw) | 0.8045 (80.45%) | L-BFGS 최적화기 및 L2 정규화 적용으로 수렴 보완 |

### 표준화 적용 모델 상세 평가 지표 (Validation Set, $N=179$)

| 평가 지표 (Metric) | 점수 (Score) |
| :--- | :---: |
| **Accuracy (정확도)** | `0.8045` |
| **Precision (정밀도)** | `0.7656` |
| **Recall (재현율)** | `0.7101` |
| **F1-score** | `0.7368` |

---

# Part 1 → Part 2 변경 사항

Part 2에서는 Part 1의 전처리 방식을 다음과 같이 변경했습니다.

| 항목 | Part 1 | Part 2 |
| :--- | :--- | :--- |
| **분할 시점** | 결측치 보간 **후** `train_test_split` | `train_test_split`을 **가장 먼저** 수행 |
| **`age` 보간** | 전체 데이터(891명) 중앙값 | `x_train` 기준 **`성별 × 객실 등급` 그룹별 중앙값** |
| **`fare` / `embarked` 보간** | — (미사용) | `x_train` 기준 객실 등급별 운임 중앙값 / 최빈 항구 |
| **표준화** | `x_train` 평균·표준편차 | `x_train` 평균·표준편차 (거리·커널·선형 모델에만 적용) |
| **피처** | 기본 6개 | 기본 6개 + 파생 7개 = **13개** |
| **모델** | 단일 로지스틱 회귀 | 부스팅·배깅·커널·선형 모델 앙상블 (시드 3개 평균) |

> Part 1은 `age` 중앙값을 분할 전 전체 데이터에서 계산했기 때문에 검증 데이터의 통계량이 보간에 섞여 들어갑니다. Part 2에서는 모든 보간·스케일링 통계량을 `x_train`에서만 산출하도록 바꿔 **데이터 누수(Data Leakage)를 차단**했습니다.

---

# Part 2. Ensemble

**데이터 누수를 방지한 전처리·피처 엔지니어링**을 수행하고, **동종/이종 모델 앙상블 조합 비교 및 Voting 전략 최적화**를 실험했습니다 (`Untitled5.ipynb`).

## 2.1 실험 개요

* **재현성(Seed) 설정:** 모든 모델 학습에 3개의 시드(`seeds = [42, 100, 2020]`)를 적용하여 예측 확률을 평균화함으로써 단일 시드 편향을 최소화
* **핵심 실험 질문:**
  1. 데이터 누수를 차단한 전처리 및 도메인 파생 변수 추가가 모델 성능에 어떤 영향을 미치는가?
  2. 동종 트리 부스팅 앙상블과 이종(부스팅 + 배깅 + 커널/선형) 모델 앙상블 중 어떤 조합이 더 우수한가?
  3. 결합 규칙(Hard Voting, Soft Voting, Weighted Soft Voting, Rank Averaging)에 따라 성능이 어떻게 달라지는가?

## 2.2 데이터 전처리 및 피처 엔지니어링 (13 Features)

검증 데이터(`x_val`)의 통계량이 학습 과정에 유입되지 않도록 `train_test_split`을 가장 먼저 수행한 후, 오직 `x_train`에서 산출한 통계량만을 사용해 결측치 보간 및 표준화를 진행했습니다.

### 결측치 처리 및 스케일링

* **`age` 결측치 보간:** 전체 중앙값이 아닌 **`성별(sex) × 객실 등급(pclass)` 그룹별 중앙값**(`x_train` 기준)으로 대체
* **`fare` / `embarked` 보간:** `x_train` 기준 객실 등급별 운임 중앙값 및 최빈 항구로 대체
* **표준화(Standardization):** 거리·커널·선형 기반 모델(`SVC`, `LogisticRegression`) 학습을 위해 `x_train`의 평균과 표준편차로 `x_train_s`, `x_val_s` 생성

### 최종 피처 목록 (총 13개)

| 구분 | 피처명 | 설명 |
| :--- | :--- | :--- |
| **기본 피처 (6개)** | `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare` | 객실 등급, 성별(0/1 인코딩), 나이, 동승 형제/배우자 수, 부모/자녀 수, 운임 |
| **결측 여부 파생 (2개)** | `has_deck`, `age_missing` | 객실(`deck`) 정보 기록 유무(0/1), 나이 결측 여부(0/1) |
| **가족 규모 파생 (3개)** | `family_size`, `family_type_소가족`, `family_type_대가족` | 총 가족 수(`sibsp + parch + 1`) 및 규모 구간화(`혼자(1명)` / `소가족(2~4명)` / `대가족(5명 이상)`) 원-핫 인코딩 |
| **탑승 항구 파생 (2개)** | `embarked_Q`, `embarked_S` | 탑승 항구(`C`, `Q`, `S`) 원-핫 인코딩 (`drop_first=True`) |

## 2.3 모델 조합 및 Voting 전략 실험 설계

### 앙상블 모델 조합 비교 (시드 3개 평균)

1. **`XGB+LGBM+GB`**: 대표적 Gradient Boosting 계열 3종 결합 (동종 앙상블 Baseline)
2. **`XGB+LGBM+Cat`**: 최신 부스팅 3대장(`XGBoost`, `LightGBM`, `CatBoost`) 결합
3. **`LGBM+RF+LR(Scaled)`**: 부스팅(`LightGBM`) + 배깅(`RandomForest`) + 선형(`LogisticRegression`) 이종 결합
4. **`Cat+RF+SVC(Scaled)`**: 대칭 트리 부스팅(`CatBoost`) + 배깅(`RandomForest`) + RBF 커널(`SVC(probability=True)`) 이종 결합

### 결합 규칙(Voting Method) 4종 비교

최고 변별력을 기록한 **`CatBoost + RandomForest + SVC(Scaled)`** 조합을 기준으로 4가지 결합 방식을 비교했습니다.

1. **Hard Voting:** 9표(3모델 × 3시드) 중 5표 이상 득표 시 생존(`1`) 판정
2. **Soft Voting (Equal):** 세 모델의 예측 확률을 `1 : 1 : 1` 동일 비율로 평균
3. **Weighted Soft Voting (`0.4 : 0.2 : 0.4`):** 변별력이 우수한 `CatBoost(0.4)`와 `SVC(0.4)`에 가중치를 부여하고 `RandomForest(0.2)`와 결합
4. **Rank Averaging:** 모델 간 예측 확률 분포 차이를 보정하기 위해 각 모델의 예측 확률 순위(`rankdata`)를 정규화하여 평균

## 2.4 주요 실험 결과 및 인사이트

* **피처 엔지니어링 효과:** 기본 6개 피처 사용 시 정체되었던 검증 정확도(`0.8212`)가 누수 방지 전처리 및 13개 파생 변수 적용 후 **`0.8380`**까지 상승했습니다.
* **이종 모델 결합 시너지:** 트리 기반 모델(`CatBoost`, `RandomForest`)의 계단식 결정 경계와 커널 기반 모델(`SVC`)의 부드러운 비선형 결정 경계가 상호 보완 작용을 일으키며 높은 ROC-AUC를 달성했습니다.
* **최종 챔피언 전략 — Weighted Soft Voting (`0.4 : 0.2 : 0.4`):** Hard Voting, 단순 Soft Voting, Rank Averaging 대비 4개 지표 모두에서 최고 성능을 기록했습니다.

| 평가 지표 (Metric) | 점수 (Score) |
| :--- | :---: |
| **Accuracy (정확도)** | `0.8380` |
| **Precision (정밀도)** | `0.8571` |
| **F1-score** | `0.7680` |
| **ROC-AUC** | `0.8599` |

---

# Part 3. Stacking

Part 2의 **데이터 누수 방지 전처리(13개 피처)** 위에 **Stacking 앙상블**을 구현하고, Part 2의 **Weighted Soft Voting(`Cat+RF+SVC`) 및 Blending과의 성능 비교**, **다단계 스태킹(Multi-layer Stacking)**, **메타 모델 가중치(`coef_`) 해석**까지 수행했습니다 (`Ensemble.ipynb`).

## 3.1 전처리 (Part 2와 동일)

* **데이터셋:** Train 712명 / Validation 179명, `test_size=0.2`, `stratify=survived`, `random_state=42`
* **데이터 누수 방지:** `train_test_split`을 가장 먼저 수행한 후, `x_train` 기준 통계량만 사용하여 결측치 보간 및 표준화(`x_train_s`, `x_val_s`) 진행
  * **`age`**: `성별(sex) × 객실 등급(pclass)` 그룹별 중앙값으로 대체
  * **`fare` / `embarked`**: 객실 등급별 운임 중앙값 및 최빈 항구로 대체
  * **최종 피처 (13개):** [Part 2의 피처 목록](#최종-피처-목록-총-13개)과 동일

## 3.2 Stacking 구조 및 동작 방식

여러 **Base Model(1단계)**의 예측 확률을 새로운 입력 피처로 만들어, **Meta Model(2단계)**이 최종 생존 여부를 학습하는 앙상블 기법입니다.

```text
[원본 학습 데이터: x_train_s (13개 피처)]
       │
       ├──► KNeighborsClassifier (n_neighbors=5)  ──┐
       ├──► RandomForestClassifier (rf)           ──┼──► 5-Fold Out-of-Fold 예측 확률
       ├──► SVC (kernel='rbf', probability=True)  ──┤         (meta_train)
       └──► LogisticRegression (lr)               ──┘               │
                                                                    ▼
                                                     [Meta Model: LogisticRegression]
                                                                    │
                                                                    ▼
                                                          최종 생존 여부 예측
```

1. **`meta_train` 생성 (5-Fold Stratified CV):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`를 사용하여 학습 데이터에 대한 Out-of-Fold(OOF) 예측 확률(`712 × 4`) 생성
2. **`meta_val` 생성:** 전체 `x_train_s`로 Base Model 4종을 다시 학습한 뒤 `x_val_s`의 예측 확률(`179 × 4`) 생성
3. **Meta Model 학습 및 예측:** `LogisticRegression(random_state=42)`이 Base Model들의 예측 확률 조합을 학습해 최종 판정

## 3.3 Stacking 단일 성능 (Base: `KNN, RF, SVC, LR` → Meta: `LR`)

| Accuracy | Precision | Recall | F1-score |
| :---: | :---: | :---: | :---: |
| `0.8212` | `0.8136` | `0.6957` | `0.7500` |

## 3.4 Weighted Soft Voting vs Stacking vs Blending

Part 2의 최고 성능 앙상블인 **`CatBoost + RandomForest + SVC` Weighted Soft Voting (`0.4 : 0.2 : 0.4`, 3시드 평균)**과 본 단계의 Stacking, 그리고 두 모델의 5:5 Blending 결과를 비교했습니다.

| 모델 전략 | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Weighted Voting (`Cat+RF+SVC`)** | **0.838** | **0.857** | 0.696 | **0.768** | **0.8599** |
| **Stacking (`KNN+RF+SVC+LR`)** | 0.810 | 0.778 | **0.710** | 0.742 | 0.8515 |
| **Blending (`Voting + Stacking`)** | 0.810 | 0.778 | **0.710** | 0.742 | 0.8542 |

* **인사이트:** Stacking의 Base Model(`KNN, RF, SVC, LR`)에는 강력한 부스팅 모델인 **`CatBoost`가 빠져 있고** 상대적으로 약한 `KNN`이 포함되어 있어 Weighted Voting 대비 종합 성능이 낮았습니다. 다만 Recall은 Stacking(`0.710`)이 소폭 우세하여 두 모델이 서로 다른 예측 성향을 가짐을 확인했습니다.

## 3.5 다단계 스태킹(Multi-layer Stacking) 실험 (Layer 1 → 4)

* **동일 선형 모델(`LogisticRegression`) 반복 적층:** 선형 결합 위에 선형 결합을 반복하더라도 결정 경계가 바뀌지 않아 Layer 1부터 Layer 4까지 성능이 **`0.8101` / F1 `0.7424`로 정체**되었습니다.
* **이종 메타 모델(`LR → RF → SVC → CatBoost`) 혼합 적층:**

| Layer | 메타 모델 | Accuracy | F1-score | ROC-AUC | 비고 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `LR` | **0.8101** | **0.7424** | 0.8515 | 종합 분류 성능 1위 |
| 2 | `RF` | 0.7933 | 0.7087 | 0.8423 | 과적합으로 하락 |
| 3 | `SVC` | 0.7989 | 0.7188 | **0.8581** | 변별력(ROC-AUC) 정점 |
| 4 | `CatBoost` | 0.7933 | 0.7087 | 0.8436 | 재하락 |

* **결론:** 타이타닉과 같은 소규모 데이터셋(712행)에서는 스태킹 층을 깊게 쌓기보다 **1층(`LR`)에서 마무리**하는 것이 가장 안정적입니다.

## 3.6 메타 모델(`LogisticRegression`) 가중치(`coef_`) 해석

메타 모델이 각 Base Model의 예측 확률에 부여한 중요도(`coef_`)를 가로 막대그래프로 시각화한 결과, **`LogisticRegression` > `RandomForest` > `KNN` > `SVC`** 순으로 가중치가 높았습니다.

* 선형 모델(`LogisticRegression`)과 배깅 모델(`RandomForest`)의 의견을 가장 크게 신뢰했습니다.
* 상대적으로 `KNN`과 `SVC`의 반영 비중은 낮게 학습되어, 모델 조합 선택이 Stacking 성능에 미치는 영향을 직관적으로 확인했습니다.

---

# 전체 성능 비교

| 단계 | 모델 | 피처 | Accuracy | Precision | F1-score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Part 1 | Logistic Regression (Scratch / sklearn, 표준화) | 6개 | 0.8045 | 0.7656 | 0.7368 |
| Part 2 | Cat + RF + SVC (Weighted Soft Voting) | 13개 | **0.8380** | **0.8571** | **0.7680** |
| Part 3 | Stacking (`KNN+RF+SVC+LR` → `LR`) | 13개 | 0.810 | 0.778 | 0.742 |
| Part 3 | Blending (Voting + Stacking, 5:5) | 13개 | 0.810 | 0.778 | 0.742 |

최종적으로 **Part 2의 Weighted Soft Voting (`Cat 0.4 + RF 0.2 + SVC 0.4`)이 전 단계 중 가장 높은 성능**을 기록했습니다.
