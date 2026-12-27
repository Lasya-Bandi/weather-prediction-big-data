# Weather Classification — Big Data Analytics

Coursework project completed during my M.S. in Computer Science at Fairleigh Dickinson University (FDU).

## Overview

* **Dataset:** Seattle daily weather dataset (`precipitation`, `temp_max`, `temp_min`, and `wind`) across multiple weather classes.
* **Preprocessing:** Label encoding on target weather classes, `StandardScaler` normalization on numerical features, and an 80:20 train-test split (`random_state=42`).
* **Models Compared:** Logistic Regression (~78% accuracy) and Gini Decision Tree (`max_depth=3`, `min_samples_leaf=5`).

