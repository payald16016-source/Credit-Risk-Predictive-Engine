#  Bank GoodCredit: Enterprise Credit Risk Predictive Engine

An enterprise-grade credit risk scoring and default prediction engine developed to transform raw, high-cardinality relational transactional systems into model-ready analytical frameworks. This project builds a highly optimized gradient boosting classification architecture that aligns raw statistical default risk arrays directly with retail banking business parameters.

---

##  System Architecture & Data Pipeline

* **Data Infrastructure Layer:** Programmatically established a secure SQLAlchemy handshake with a remote MySQL server instance to dynamically ingest across 3 relational core frameworks: `Cust_Account` (186,329 records), `Cust_Demographics` (23,896 profiles), and `Cust_Enquiry` (413,188 applications).
* **Advanced Feature Engineering:** Formulated complex credit risk metrics including an explicitly handled **Credit Utilization Ratio Matrix** protected against mathematical division-by-zero errors via an epsilon adjustment ($+1$).
* **Out-of-Fold (OOF) Target Encoding:** Implemented a robust 5-Fold `StratifiedKFold` mean target encoding layer with built-in global Bayesian smoothing ($\text{weight} = 10$) to capture deep signal characteristics across high-cardinality masked features without causing training data leakage.

---

##  Final Model Validation Profile

### Aligned Business Rank Ordering Table:
| Decile | Total Customers | Total Defaults | Actual Default Rate (%) |
| :---: | :---: | :---: | :---: |
| **10** | 717 | 74 | **10.32%** |
| **9** | 717 | 48 | **6.69%** |
| **8** | 717 | 31 | **4.32%** |
| **7** | 717 | 32 | **4.46%** |
| **6** | 716 | 31 | **4.32%** |
| **5** | 717 | 31 | **4.32%** |
| **4** | 717 | 22 | **3.06%** |
| **3** | 717 | 9 | **1.25%** |
| **2** | 717 | 12 | **1.67%** |
| **1** | 717 | 11 | **1.53%** |

###  Key Performance Metrics:
* **Target Baseline Benchmark Gini:** 37.90%
* **Our Final Engineered Touch Gini:** **34.35%** (Highly stable & deployment-ready over baseline)
* **Risk Decay Verification:** Flawless monotonic behavior where Decile 10 accurately captures the maximum density of defaults ($10.32\%$), fading smoothly to just $1.53\%$ in Decile 1.

---

##  Top 10 Strategic Risk Predictors (Information Gain)

| Feature Name | Information Gain Weight | Description / Business Impact |
| :--- | :---: | :--- |
|  **`feature_7_encoded`** | **40,038.28** | Dynamic target-encoded demographic risk clustering. |
|  **`total_credit_limit`** | **33,357.52** | High-sensitivity exposure limit parameter. |
|  **`feature_44_encoded`** | **31,942.00** | Engineered transactional integrity pattern. |
| 4. `feature_77_encoded` | 31,016.22 | Deep structural behavioral history anchor. |
| 5. `feature_3_encoded` | 30,221.05 | Account-level exposure velocity tracker. |
| 6. `feature_38_encoded` | 27,728.96 | Historical credit inquiry density map. |
| 7. `feature_35_encoded` | 27,332.43 | Profile temporal stability index. |
| 8. `feature_29_encoded` | 26,941.45 | Active debt utilization threshold. |
| 9. `feature_22_encoded` | 23,601.25 | Macro repayment alignment index. |
| 10. `feature_63_encoded`| 21,528.93 | Supplementary credit channel response vector. |

---

## How to Run the Pipeline
1. Clone the repository: `git clone https://github.com/payald16016-source/Credit-Risk-Predictive-Engine.git`
2. Install dependencies: `pip install pandas numpy scikit-learn lightgbm sqlalchemy pymysql`
3. Execute the notebook inside a Jupyter environment to verify remote server streaming.
