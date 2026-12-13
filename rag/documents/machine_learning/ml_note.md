# Machine Learning Notes

A practical introduction to core machine learning concepts. This file can be used as a Markdown knowledge-base document for a Retrieval-Augmented Generation (RAG) project.

## 1. What Is Machine Learning?

Machine Learning (ML) is a branch of Artificial Intelligence (AI) that enables computers to learn patterns from data and use those patterns to make predictions or decisions without writing a separate rule for every situation.

For example, instead of manually writing rules to identify spam emails, we can train a model using examples of spam and non-spam emails.

### Basic ML workflow

```text
Collect data
    |
    v
Clean and prepare data
    |
    v
Explore data
    |
    v
Split into training and test sets
    |
    v
Choose and train a model
    |
    v
Evaluate performance
    |
    v
Deploy and monitor
```

## 2. Types of Machine Learning

### 2.1 Supervised Learning

Supervised learning uses labeled data. Each training example contains input features and a known target.

Two common tasks:

- **Classification:** Predicts a category, such as spam/not spam or fraud/legitimate.
- **Regression:** Predicts a continuous number, such as house price or sales revenue.

Common algorithms include Linear Regression, Logistic Regression, Decision Trees, Random Forest, Support Vector Machines, K-Nearest Neighbors, and Gradient Boosting.

### 2.2 Unsupervised Learning

Unsupervised learning uses data without target labels. It attempts to discover patterns or structure.

- **Clustering:** Groups similar examples, such as customer segmentation.
- **Dimensionality reduction:** Represents data with fewer variables, such as Principal Component Analysis (PCA).
- **Anomaly detection:** Identifies unusual observations.

Common algorithms include K-Means, DBSCAN, Hierarchical Clustering, and PCA.

### 2.3 Reinforcement Learning

Reinforcement Learning (RL) trains an agent to make decisions by interacting with an environment. The agent observes a state, chooses an action, receives a reward or penalty, and learns a policy to maximize long-term reward.

Examples include game-playing agents, robotics, and resource allocation.

## 3. Important Terminology

- **Dataset:** A collection of examples used for analysis and model development.
- **Sample/observation:** One row or individual example.
- **Feature:** An input variable used by a model.
- **Label/target:** The value a supervised model is trained to predict.
- **Model:** A learned function or system that maps inputs to predictions.
- **Training:** Adjusting model parameters using data.
- **Inference:** Using a trained model to make predictions.
- **Parameter:** A value learned during training.
- **Hyperparameter:** A configuration chosen before or during training, such as tree depth or learning rate.
- **Loss function:** Measures prediction error during training.
- **Optimizer:** Updates model parameters to reduce the loss.

## 4. Dataset Splitting and Data Leakage

A dataset is commonly divided into:

- **Training set:** Used to fit the model.
- **Validation set:** Used to compare models and tune hyperparameters.
- **Test set:** Used for final evaluation on data not used for training or tuning.

A possible split is 70% training, 15% validation, and 15% testing. The best proportions depend on dataset size and the task.

**Data leakage** occurs when information unavailable at prediction time influences training or evaluation. It can make results look better than real-world performance.

Examples:
- Scaling the full dataset before splitting.
- Including a feature that directly reveals the target.
- Using future information to predict an earlier event.

Usually, split the data first. Fit preprocessing transformations on training data only, then apply those fitted transformations to validation, test, and future data.

## 5. Data Preprocessing

Real-world data may contain missing values, inconsistent formats, duplicate rows, outliers, and categorical variables.

### 5.1 Missing values

Possible approaches include:
- Removing rows or columns when appropriate.
- Filling numerical values with a statistic such as the median.
- Filling categorical values with the most frequent category or an explicit unknown category.
- Using model-based imputation when justified.

Do not automatically fill every missing value with zero. Zero may have a real meaning.

### 5.2 Encoding categorical features

Many algorithms require numerical input.

- **One-hot encoding:** Creates a binary column for each category.
- **Ordinal encoding:** Maps ordered categories to integers when a meaningful order exists.
- **Label encoding:** Commonly used for target class labels. Arbitrary integer codes for nominal input features can incorrectly imply an order.

### 5.3 Feature scaling

Scaling places numerical features on comparable ranges.

- **Standardization:** Uses the training mean and standard deviation.
- **Min-max scaling:** Maps values into a chosen range, often 0 to 1.
- **Robust scaling:** Uses statistics such as the median and interquartile range.

Scaling is especially important for distance-based and gradient-based algorithms such as KNN, SVM, and many neural networks. Tree-based models generally do not require it.

### 5.4 Outliers

An outlier is an observation unusually far from most other observations. Investigate whether it is an error or a valid rare event before deciding to remove, transform, or cap it. Rare observations may be important in applications such as fraud detection.

## 6. Common Machine Learning Algorithms

### 6.1 Linear Regression

Linear Regression predicts a continuous target by modeling a linear relationship between input features and the target.

For one feature:

```text
y = mx + b
```

`y` is the prediction, `x` is the input, `m` is the slope, and `b` is the intercept. A common objective is to minimize Mean Squared Error.

### 6.2 Logistic Regression

Despite its name, Logistic Regression is commonly used for classification. It estimates a probability using the sigmoid function:

```text
p = 1 / (1 + exp(-z))
```

A threshold is applied to the probability to choose a class. A threshold of 0.5 is common but is not always optimal.

### 6.3 Decision Tree

A Decision Tree makes predictions by repeatedly splitting data according to feature conditions.

Advantages:
- Easy to interpret.
- Can model nonlinear relationships.
- Usually does not require feature scaling.

Limitations:
- Can overfit when too deep.
- Small data changes can produce a different tree.

### 6.4 Random Forest

Random Forest combines predictions from multiple decision trees trained using randomized samples and feature subsets. Trees vote for a class in classification or their predictions are averaged in regression.

It often works well on tabular data and can model nonlinear relationships. It is generally less interpretable than one small tree and may require more computation.

### 6.5 Support Vector Machine

A Support Vector Machine (SVM) seeks a decision boundary that separates classes with a large margin. Kernel functions can support nonlinear boundaries. SVM performance can depend strongly on feature scaling and hyperparameter choices.

### 6.6 K-Nearest Neighbors

KNN predicts using the labels or values of nearby training examples. Classification commonly uses majority voting; regression commonly averages neighbors' target values. KNN is sensitive to feature scales and can be slow on large datasets.

### 6.7 Gradient Boosting

Gradient Boosting builds models sequentially. Each new model attempts to improve on errors made by the existing ensemble. Popular implementations include XGBoost, LightGBM, and CatBoost.

## 7. Model Evaluation Metrics

The correct metric depends on the task and the cost of different errors.

### 7.1 Classification metrics

- **Accuracy:** Fraction of all predictions that are correct.
- **Precision:** Of predicted positive examples, the fraction that are truly positive.
- **Recall:** Of truly positive examples, the fraction correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Counts true positives, true negatives, false positives, and false negatives.
- **ROC-AUC:** Measures how well a model ranks positive examples above negative examples across thresholds.
- **PR-AUC:** Summarizes the precision-recall trade-off and is often useful when the positive class is rare.

For binary classification:

```text
                 Predicted
                 Negative   Positive
Actual Negative     TN         FP
Actual Positive     FN         TP
```

```text
Accuracy  = (TP + TN) / (TP + TN + FP + FN)
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * Precision * Recall / (Precision + Recall)
```

Accuracy can be misleading on imbalanced datasets. If only 1% of transactions are fraudulent, predicting every transaction as legitimate gives 99% accuracy but detects no fraud.

### 7.2 Regression metrics

- **MAE:** Average absolute difference between actual and predicted values.
- **MSE:** Average squared prediction error.
- **RMSE:** Square root of MSE, expressed in the target's units.
- **R-squared:** Measures explained target variance relative to a mean-baseline model. It can be negative on test data.

Choose metrics that reflect the real cost of prediction errors.

## 8. Overfitting and Underfitting

**Overfitting** occurs when a model learns training data too closely, including noise, and performs poorly on unseen data. A common sign is very high training performance but much lower validation performance.

Ways to reduce overfitting:
- Use more representative training data.
- Reduce model complexity.
- Apply regularization.
- Use early stopping.
- Use cross-validation for model selection.
- Check for data leakage.

**Underfitting** occurs when a model is too simple to learn important patterns. It performs poorly on both training and validation data. Possible remedies include using a more expressive model, adding useful features, reducing excessive regularization, or improving data quality.

## 9. Bias-Variance Trade-off

- **Bias:** Error caused by overly simple assumptions.
- **Variance:** Error caused by a model being too sensitive to changes in training data.

High bias may lead to underfitting. High variance may lead to overfitting. Model development aims to balance these errors while checking performance on unseen data.

## 10. Cross-Validation

In k-fold cross-validation:

1. Divide training data into `k` folds.
2. Train on `k-1` folds.
3. Evaluate on the remaining fold.
4. Repeat until every fold has been used for validation.
5. Average the evaluation results.

Stratified k-fold helps preserve class proportions for classification. For time-series data, use chronological or time-aware splits rather than randomly mixing past and future observations.

## 11. Class Imbalance

A dataset is imbalanced when one class has many more examples than another. Examples include fraud detection, disease screening, and equipment failure prediction.

Possible techniques:
- Use class weights.
- Try random oversampling or undersampling.
- Use SMOTE carefully on training data only.
- Adjust the classification threshold.
- Evaluate precision, recall, F1, PR-AUC, and the confusion matrix.

Perform resampling only within training data or inside each cross-validation training fold. Resampling the full dataset before splitting can cause leakage.

## 12. Hyperparameter Tuning

Hyperparameters control model configuration.

Examples:
- Decision Tree: `max_depth`, `min_samples_split`.
- Random Forest: `n_estimators`, `max_features`, `max_depth`.
- KNN: `n_neighbors`.
- SVM: `C`, `kernel`, `gamma`.
- Neural Network: learning rate, batch size, number of layers, and number of units.

Common strategies:
- **Grid Search:** Tests a specified grid of combinations.
- **Random Search:** Samples combinations from defined ranges.
- **Bayesian optimization:** Uses previous trials to guide the next configuration to test.

Tune with training and validation data or cross-validation. Keep the test set for final evaluation.

## 13. Neural Networks and Deep Learning

A neural network consists of connected layers of artificial neurons.

- **Input layer:** Receives input features.
- **Hidden layers:** Learn intermediate representations.
- **Output layer:** Produces a prediction.

A neuron computes a weighted sum plus a bias, then applies an activation function.

Common activation functions:
- **ReLU:** Commonly used in hidden layers.
- **Sigmoid:** Often used for a binary output probability.
- **Softmax:** Often used to produce probabilities across multiple classes.
- **Tanh:** Produces values between -1 and 1.

During training, backpropagation computes gradients and an optimizer such as Adam updates weights.

Common deep learning architectures:
- **CNNs:** Often used for images and spatial patterns.
- **RNNs:** Designed for sequential data.
- **LSTMs and GRUs:** Recurrent architectures designed to capture longer-range sequence information.
- **Transformers:** Use attention mechanisms and are widely used in language, vision, and multimodal systems.

Deep learning often requires more data and computation than traditional ML, although requirements depend on the task and model.

## 14. Feature Engineering

Feature engineering creates or transforms input variables to help a model learn useful patterns.

Examples:
- Extract day of week or month from a timestamp.
- Calculate a customer's average transaction amount.
- Create a ratio between meaningful measurements.
- Aggregate historical activity over a defined time window.

Feature engineering must respect prediction time. A fraud model must not use information that becomes available only after a transaction has been investigated.

## 15. Machine Learning in Finance

Machine learning can support financial analysis, but predictions are uncertain and financial data changes over time.

Potential applications:
- Fraud and suspicious transaction detection.
- Credit risk assessment.
- Customer segmentation.
- Transaction categorization.
- Demand and cash-flow forecasting.
- Market regime classification.
- Portfolio risk analysis.
- News and sentiment analysis.

### Financial time-series considerations

- Use chronological train, validation, and test periods.
- Avoid look-ahead bias: features must use only information available at prediction time.
- Consider transaction costs, slippage, liquidity, and risk when evaluating trading strategies.
- Compare a strategy with a simple baseline.
- Monitor performance because market behavior can change.
- Historical backtest results do not guarantee future performance.

A machine learning prediction should be treated as one input to a decision process, not as a guarantee of profit.

## 16. End-to-End Classification Project

A typical tabular classification project can follow this sequence:

1. Define the prediction target and intended use.
2. Load the dataset and inspect rows, columns, types, and target distribution.
3. Check duplicates, missing values, invalid values, and possible leakage.
4. Split data into training, validation, and test sets.
5. Build preprocessing steps for numerical and categorical features.
6. Train a simple baseline model.
7. Train and compare suitable algorithms.
8. Tune hyperparameters using validation data or cross-validation.
9. Select an operating threshold if the task requires one.
10. Evaluate once on the held-out test set.
11. Save the preprocessing pipeline and model together.
12. Deploy, monitor, and periodically reassess the model.

## 17. Quick Revision

| Concept | Meaning |
|---|---|
| Supervised learning | Learns from labeled examples |
| Unsupervised learning | Finds patterns in unlabeled data |
| Reinforcement learning | Learns actions using rewards and penalties |
| Classification | Predicts a category |
| Regression | Predicts a numerical value |
| Feature | Input variable |
| Target | Value to predict |
| Overfitting | Learns training data too closely |
| Underfitting | Fails to learn important patterns |
| Regularization | Penalizes overly complex models |
| Cross-validation | Repeats training and validation across data folds |
| Embedding | Numerical representation of data |
| Inference | Making predictions with a trained model |

## 18. Further Reading

- Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
- pandas documentation: https://pandas.pydata.org/docs/
- NumPy documentation: https://numpy.org/doc/
- TensorFlow tutorials: https://www.tensorflow.org/tutorials
- PyTorch tutorials: https://pytorch.org/tutorials/
- Google Machine Learning Crash Course: https://developers.google.com/machine-learning/crash-course

---

**Note:** These are introductory educational notes. Algorithm choice, preprocessing, evaluation metrics, and deployment practices should be adapted to the specific dataset and application.
