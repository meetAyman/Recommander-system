# Multimodal H&M fashion recommendations

This project predicts which fashion articles a customer will buy in the next seven days. It retrieves candidates from purchase history and reranks them using transaction features, image and text similarity, and a LightGCN purchase graph. The catalog covers **105,542 articles**.

## Results

| Evaluation | MAP@12 | Protocol |
| --- | ---: | --- |
| Local temporal test | **0.031996** (3.1996%) | September 16–22, 2020. 63,057 customers with earlier purchases. |
| Kaggle late submission | **0.02515** (2.515%) | Hidden competition test week. Leaderboard split unspecified. |

The local test and the Kaggle submission cover different weeks and customer populations. The submission contained 12 ranked articles for each of the **1,371,980** customer IDs provided by Kaggle. [Competition data and evaluation](https://www.kaggle.com/c/h-and-m-personalized-fashion-recommendations/).

At the validation-selected list length of **21**, the local test achieved **8.92% Recall@21**, **1.05% Precision@21**, and **1.76% F1@21**.

## How it works

1. **Customer history and item catalog.** Build each prediction using transactions available by its cutoff. The local ranker learns from six consecutive target weeks, followed by a validation week and a test week.
2. **Candidate retrieval.** Start with recently popular items, then add co-purchases and items the customer previously bought. The resulting shortlist contains at most **4,504 distinct articles** per customer.
3. **Content similarity.** Encode photos with CLIP ViT-B/32 and catalog text with Long-CLIP-B. Fuse the two vectors with masked attention. Compare each article with a profile built from the customer’s recent purchases.
4. **Collaborative similarity.** Fit a two-layer LightGCN on the customer–article graph available at each cutoff. Learn graph embeddings with Bayesian Personalized Ranking.
5. **Reranking.** Score each customer–candidate pair with a **17 → 48 → 24 → 1** MLP trained using a listwise objective. The validation recall curve selects **21** suggestions for the local evaluation. Kaggle requires a list of **12**.

## Technical report

The report develops the equations and intuition for each stage, including the retrieval recall ceiling, modality fusion, sparse LightGCN updates, the 17 ranker inputs, the listwise loss, and the evaluation protocol. It records the training and selection decisions alongside the observed results.

- [Technical report (PDF)](hm-recommender-technical-report.pdf)
- [Editable LaTeX manuscript](hm-recommender-technical-report.tex)

The project implementation is private. This repository contains the project description and report.
