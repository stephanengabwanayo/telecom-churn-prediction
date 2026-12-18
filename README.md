# Predicting Telecom Customer Churn

A personal learning project: predicting which mobile phone customers will leave their provider (churn), using their usage and account data.

Done in November 2026 in my own time, to practice data cleaning, visualization and classification models.

![Correlation heatmap of the 15 features most related to churn](correlation_heatmap.png)

*The 15 features most related to churn. Even the strongest, days with the current phone (`eqpdays`), has a correlation of only 0.11 with churn, which shows how challenging this dataset is.*

## Data

Two tables, `Client.csv` and `Record.csv`, joined on `Customer_ID`: 100,000 customers and 100 columns, including call minutes, dropped calls, customer-care calls, revenue, handset age and whether the customer churned. The data is synthetic (not real customers) and was built to be challenging.

The data files are not included in this repository.

## What I did

1. **Merging:** joined the two tables on `Customer_ID` (one row per customer).
2. **Feature selection:** not every column is related to churn from a business point of view, so I used business knowledge of why customers leave to choose 4 features:
   - change in monthly minutes (`change_mou`): customers who use the service less may be about to leave
   - dropped calls (`drop_vce_Mean`): poor service quality
   - customer-care calls (`custcare_Mean`): problems the customer had to report
   - days with the current phone (`eqpdays`): customers with old phones may switch provider to get a new one
3. **Cleaning:** filled 891 missing `change_mou` values with the median and removed 1 row with a missing `eqpdays`.
4. **Exploration:** histograms, boxplots by churn, and a correlation heatmap of the 15 features most related to churn.
5. **Modeling:** split the data 75/25 (stratified), scaled the features, and trained logistic regression, random forest and XGBoost.

## Results (test set, 25,000 customers)

| Model | Accuracy |
|---|---|
| Logistic regression | 0.55 |
| Random forest | 0.55 |
| XGBoost | **0.58** |

About half of the customers churned, so a random guess would be right about 50% of the time. XGBoost did best with 58%. The dataset was designed to be difficult, so a modest improvement over guessing is expected.

## What I learned and next steps

- `classification_report` expects `(y_test, y_pred)`. In the notebook the two are reversed, so the precision and recall values are swapped. Accuracy is not affected.
- Missing values should be filled after the train/test split, using only the training data.
- Tuning the models (for example with GridSearchCV) could improve the results.

## Tools

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost · Google Colab
