# CODSOFT Task 3: Customer Churn Prediction

## Objective
Predict whether a bank customer will leave (churn) using Machine Learning.

## Dataset
Churn_Modelling.csv (10,000 customers). Target column: Exited (1 = customer left, 0 = stayed).

## Approach
1. Loaded data and removed useless columns (RowNumber, CustomerId, Surname)
2. Converted Geography and Gender to numbers (one-hot encoding)
3. Train-test split (80/20, stratified) and StandardScaler
4. Trained Logistic Regression, Random Forest and Gradient Boosting
5. Evaluated using accuracy, precision, recall and F1-score
6. Plotted top 10 factors affecting churn (feature_importance.png)

## Results (churn class = 1)

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| Random Forest | 0.863 | 0.778 | 0.457 | 0.576 |
| Gradient Boosting | 0.870 | 0.793 | 0.489 | 0.605 |

Logistic Regression results are in the full output below.

## Conclusion
Gradient Boosting gave the best results among the tree-based models.
Recall is lower than accuracy, so the models still miss some customers who actually leave.

## How to run
pip install pandas scikit-learn matplotlib
python churn.py

## Full output

    Shape: (10000, 14)
       RowNumber  CustomerId   Surname  ...  IsActiveMember EstimatedSalary Exited
    0          1    15634602  Hargrave  ...               1       101348.88      1
    1          2    15647311      Hill  ...               1       112542.58      0
    2          3    15619304      Onio  ...               0       113931.57      1
    3          4    15701354      Boni  ...               0        93826.63      0
    4          5    15737888  Mitchell  ...               1        79084.10      0
    
    [5 rows x 14 columns]
    
    Churn count (0 = stayed, 1 = left):
    Exited
    0    7963
    1    2037
    Name: count, dtype: int64
    
    ===== Logistic Regression =====
    Accuracy: 0.808
    [[1540   53]
     [ 331   76]]
                  precision    recall  f1-score   support
    
               0      0.823     0.967     0.889      1593
               1      0.589     0.187     0.284       407
    
        accuracy                          0.808      2000
       macro avg      0.706     0.577     0.586      2000
    weighted avg      0.775     0.808     0.766      2000
    
    
    ===== Random Forest =====
    Accuracy: 0.863
    [[1540   53]
     [ 221  186]]
                  precision    recall  f1-score   support
    
               0      0.875     0.967     0.918      1593
               1      0.778     0.457     0.576       407
    
        accuracy                          0.863      2000
       macro avg      0.826     0.712     0.747      2000
    weighted avg      0.855     0.863     0.849      2000
    
    
    ===== Gradient Boosting =====
    Accuracy: 0.87
    [[1541   52]
     [ 208  199]]
                  precision    recall  f1-score   support
    
               0      0.881     0.967     0.922      1593
               1      0.793     0.489     0.605       407
    
        accuracy                          0.870      2000
       macro avg      0.837     0.728     0.764      2000
    weighted avg      0.863     0.870     0.858      2000
    
    
    Graph saved as feature_importance.png
