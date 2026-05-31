# Bank GoodCredit: Credit Risk Predictive Engine & ML Pipeline

An enterprise-grade credit risk scoring and default prediction engine developed to transform raw, high-cardinality relational transactional systems into model-ready analytical frameworks. This project builds a highly optimized gradient boosting classification architecture that aligns raw statistical default risk arrays directly with retail banking business parameters.

## System Architecture & Data Pipeline
* **Data Infrastructure Layer:** Programmatically established a secure SQLAlchemy handshake with a remote MySQL server instance to dynamically ingest across 3 relational core frameworks: `Cust_Account` (186,329 records), `Cust_Demographics` (23,896 profiles), and `Cust_Enquiry` (413,188 applications).
* **Advanced Feature Engineering:** Formulated complex credit risk metrics including an explicitly handled **Credit Utilization Ratio Matrix** protected against mathematical division-by-zero errors via an epsilon adjustment ($+1$).
* **Out-of-Fold (OOF) Target Encoding:** Implemented a robust 5-Fold `StratifiedKFold` mean target encoding layer with built-in global Bayesian smoothing ($\text{weight} = 10$) to capture deep signal characteristics across high-cardinality masked features without causing training data leakage.
