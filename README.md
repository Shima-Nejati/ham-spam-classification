# Ham/Spam Email Classifier

A machine learning project for classifying emails as ham (legitimate) or spam using two different algorithmic approaches. This project compares the effectiveness of Decision Tree and Naive Bayes classifiers on the SpamAssassin public corpus dataset.

## Project Overview

This project implements and evaluates two machine learning pipelines for email classification:

1. **Decision Tree Classifier** - Uses HashingVectorizer and TF-IDF transformation
2. **Multinomial Naive Bayes Classifier** - Uses TF-IDF vectorization optimized for text classification

Both approaches preprocess email content, extract features, and predict whether an email is legitimate (ham) or unwanted (spam).

## Files

- **ham-spam-detector.ipynb** - Decision Tree based classifier implementation
  - Feature extraction with HashingVectorizer
  - TF-IDF transformation
  - Decision Tree classification
  - Performance metrics and confusion matrix visualization

- **ham-spam-nb.ipynb** - Multinomial Naive Bayes classifier implementation
  - TF-IDF vectorization with text optimization
  - Multinomial Naive Bayes classification
  - Feature importance analysis (top spam/ham indicators)
  - Performance metrics and confusion matrix visualization

## Dataset

Both notebooks use the **SpamAssassin public corpus** dataset, which contains:
- Ham (legitimate) emails - labeled as 0
- Spam emails - labeled as 1

The data is split into 80% training and 20% testing sets using stratified sampling.

## Requirements

```
pandas
scikit-learn
matplotlib
seaborn
numpy
```

## Project Structure

```
ml-cyber/
├── ham-spam-detector.ipynb     # Decision Tree approach
├── ham-spam-nb.ipynb           # Naive Bayes approach
└── spamassassin-public-corpus/ # Email dataset
    ├── ham/                    # Legitimate emails
    └── spam/                   # Spam emails
```

## Usage

1. Ensure you have the SpamAssassin public corpus dataset in the `spamassassin-public-corpus/` directory
2. Install required dependencies
3. Open either notebook in Jupyter or VS Code
4. Run cells sequentially to:
   - Load and explore the email data
   - Train the classifier pipeline
   - Evaluate performance with accuracy and classification metrics
   - Visualize results with confusion matrices

## Key Features

### Feature Engineering
- **HashingVectorizer** (ham-spam-detector): Converts text to fixed-size feature vectors
- **TfidfVectorizer** (ham-spam-nb): Converts text to weighted term frequencies, optimized for text classification

### Model Evaluation
- **Accuracy Score**: Overall classification correctness
- **Confusion Matrix**: Breakdown of true positives, false positives, true negatives, and false negatives
- **Classification Report**: Precision, recall, and F1-score for each class
- **Feature Analysis**: Identification of top words indicative of spam vs. ham (Naive Bayes only)

## Results

Both notebooks output:
- Accuracy metrics on test data
- Detailed classification reports
- Visual confusion matrices
- Top discriminative words (Naive Bayes approach)

## Algorithm Comparison

| Aspect | Decision Tree | Naive Bayes |
|--------|---------------|-------------|
| Feature Space | 2^4 = 16 hashed features | Variable TF-IDF features |
| Complexity | Tree-based decision boundaries | Probabilistic classification |
| Interpretability | Decision paths | Word probability analysis |
| Best For | Non-linear patterns | Text classification |

## Notes

- Both pipelines handle encoding errors gracefully when reading email files
- Stratified train-test split ensures balanced class distribution
- Visualizations use Seaborn heatmaps for clarity
- The Naive Bayes approach includes feature importance analysis to understand classifier decisions
