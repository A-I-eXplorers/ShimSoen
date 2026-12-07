# Titanic Survival Prediction: Logistic Regression from Scratch vs. Scikit-learn

타이타닉(Titanic) 데이터셋을 활용하여 **로지스틱 회귀(Logistic Regression) 모델을 NumPy로 직접 구현(From Scratch)**하고, 데이터 전처리(표준화) 유무에 따른 성능 변화 및 `scikit-learn` 내장 모델과의 결과를 비교 분석한 실험 프로젝트입니다.

---

## 프로젝트 개요

* **목표:**
  1. 시그모이드(Sigmoid) 함수, 이진 교차 엔트로피(Binary Cross-Entropy) 손실 함수, 경사 하강법(Gradient Descent)을 직접 구현하여 로지스틱 회귀의 학습 메커니즘 이해
  2. 피처 스케일링(Standardization) 적용 전·후의 손실 수렴 안정성 및 검증 정확도(Validation Accuracy) 비교
  3. 직접 구현한 모델과 `sklearn.linear_model.LogisticRegression`의 성능 정합성 검증
* **데이터셋:** Seaborn 내장 `titanic` 데이터셋 (총 891개 샘플)
* **개발 환경:** Google Colab (Python 3, NumPy, Pandas, Seaborn, Scikit-learn)

---

## 데이터 전처리 및 분할 (Data Preprocessing & Split)

1. **피처 및 타겟 선택**
   * **입력 피처 ($X$):** `pclass` (객실 등급), `sex` (성별), `age` (나이), `sibsp` (형제/배우자 수), `parch` (부모/자녀 수), `fare` (운임) — 총 6개 변수
   * **타겟 변수 ($y$):** `survived` (생존 여부: `0` = 사망, `1` = 생존)
2. **결측치 처리 및 인코딩**
   * `age` 결측치: 중앙값(`median`)으로 대체 (`df['age'].fillna(df['age'].median())`)
   * `sex` 범주형 인코딩: `{'male': 0, 'female': 1}` 매핑
3. **데이터 분할 (Train / Validation Split)**
   * 비율: 학습용 80% (`712`개) / 검증용 20% (`179`개)
   * 옵션: `stratify=y`, `random_state=42` 적용으로 클래스 비율 유지 및 재현성 확보
4. **표준화 (Standardization / Z-score Scaling)**
   * 데이터 누수(Data Leakage) 방지를 위해 **학습 데이터(`x_train`)의 평균과 표준편차만**을 사용하여 학습 및 검증 데이터 변환:
     $$x_{	ext{scaled}} = rac{x - \mu_{	ext{train}}}{\sigma_{	ext{train}}}$$

---

## 모델 구현 (Logistic Regression from Scratch)

### 1. 핵심 수식 및 함수
* **선형 결합:** $z = Xw + b$
* **시그모이드 활성화 함수:**
  $$\hat{y} = \sigma(z) = rac{1}{1 + e^{-z}}$$
* **이진 교차 엔트로피 손실 함수 (Binary Cross-Entropy Loss):**
  $$\mathcal{L}(y, \hat{y}) = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i + \epsilon) + (1 - y_i) \log(1 - \hat{y}_i + \epsilon) \right] \quad (\epsilon = 10^{-15})$$
* **경사 하강법 파라미터 업데이트:**
  $$dw = rac{1}{N} X^T (\hat{y} - y), \quad db = rac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)$$
  $$w \leftarrow w - \eta \cdot dw, \quad b \leftarrow b - \eta \cdot db$$

### 2. 하이퍼파라미터 설정
* **가중치 초기화:** $w = \mathbf{0} \in \mathbb{R}^6$, $b = 0.0$
* **학습률 (Learning Rate, $\eta$):** `0.1`
* **에포크 (Epochs):** `1000`
* **분류 임계값 (Threshold):** `0.5` ($\hat{y} \ge 0.5 
ightarrow 1$, 그 외 $0$)

---

## 실험 결과 및 비교 분석

### 1. 전처리(표준화) 유무 및 구현 방식별 검증 성능 비교

| 모델 구분 | 데이터 스케일링 | 검증 정확도 (Accuracy) | 비고 |
| :--- | :---: | :---: | :--- |
| **직접 구현 (NumPy)** | **적용 (Standardized)** | **0.8045** (80.45%) | 손실 함수가 `0.6931` → `0.4397`로 안정적 수렴 |
| **직접 구현 (NumPy)** | 미적용 (Raw) | 0.6480 (64.80%) | 피처 스케일 차이로 인한 기울기 진동 및 발산 |
| **Scikit-learn 내장 모델** | 적용 (Standardized) | **0.8045** (80.45%) | 직접 구현 모델과 소수점 4자리까지 동일한 정확도 달성 |
| **Scikit-learn 내장 모델** | 미적용 (Raw) | 0.8045 (80.45%) | L-BFGS 최적화기 및 내부 정규화 적용으로 수렴 보완 |

### 2. 표준화 적용 모델 상세 평가 지표 (Validation Set, $N=179$)

| 평가 지표 (Metric) | 점수 (Score) |
| :--- | :---: |
| **Accuracy (정확도)** | `0.8045` |
| **Precision (정밀도)** | `0.7656` |
| **Recall (재현율)** | `0.7101` |
| **F1-score** | `0.7368` |
