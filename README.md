# Pulsar Detection with Random Forests, K-Means, and t-SNE

This repository contains a machine learning project using the **HTRU2 dataset** to classify pulsar signals. The project explores **imbalanced classification**, unsupervised techniques for reducing data requirements, and end-to-end **pipeline-based modeling** with preprocessing and Random Forests.

> **Note:** The random seed value is fixed at 42 wherever applicable for reproducibility.

## Dataset

The HTRU2 dataset is available at:  
- [UCI Repository](https://archive.ics.uci.edu/dataset/372/htru2)  
- [Kaggle Dataset](https://www.kaggle.com/datasets/charitarth/pulsar-dataset-htru2)  

- **Features:** 8 continuous variables describing pulsar signals (last column is the target).  
- **Target:** 0 = non-pulsar, 1 = pulsar  

## Assignment Overview

1. **Load and Explore Dataset**  
   - Load `HTRU_2.csv` and present feature names, data types, and descriptive statistics.  
   - Check for missing values.  
   - Discuss necessary preprocessing for Random Forest, k-means clustering, and t-SNE.

2. **Train-Test Split and Pipeline Setup**  
   - Split data into **80% training** and **20% testing**, maintaining target distribution.  
   - Verify similarity of target distributions between sets.  
   - Create a pipeline combining preprocessing (if needed) and a Random Forest classifier.

3. **Random Forest Hyperparameter Tuning**  
   - Perform 5-fold grid search cross-validation on:  
     - `n_estimators`: [50, 100]  
     - `min_samples_leaf`: [1, 5]  
     - `max_depth`: [10, None]  
   - Use the best model to classify the test set.  
   - Print classification report and comment on results.

4. **Feature Importance Analysis**  
   - Identify the most important features according to the trained Random Forest classifier.

5. **Representative Sampling with K-Means**  
   - For different numbers of clusters (`k = 5, 10, 25`):  
     - Apply k-means clustering on positive instances.  
     - Select closest instances to centroids as representative samples.  
     - Repeat for negative instances, maintaining class ratios.  
     - Merge representative samples to create a new training set.  
     - Train a Random Forest using 5-fold grid search and evaluate on the test set.  
   - Comment on classification performance after reducing data with clustering.

6. **t-SNE Visualization**  
   - Apply t-SNE to the test set to visualize two classes in 2D.  
   - Discuss the observed class separation and its relationship to the classification results.

## Requirements

- Python 3.x  
- Libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`  

## How to Run

1. Clone the repository:  
   ```bash
   git clone https://github.com/daffycriss/pulsar_detection_with_random_forests_k_means_and_t_sne.git

2. Open the Jupyter Notebook:
   jupyter notebook HTRU2_Pulsar_Detection.ipynb

3. Follow the notebook to load data, build pipelines, perform Random Forest modeling, apply k-means for representative sampling, and visualize results with t-SNE.

## Outcome

This project demonstrates an end-to-end workflow for pulsar detection with imbalanced data, including feature analysis, pipeline-based modeling, hyperparameter tuning, unsupervised clustering to reduce training data, and visualization with t-SNE.
