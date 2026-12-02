# Spam Detection Filter (Machine Learning)

A text classifier that labels SMS/messages as **SPAM** or **NOT SPAM (ham)**.

- **Dataset:** SMS Spam Collection (5,169 unique messages after removing duplicates; 653 spam, 4,516 ham)
- **Features:** TF-IDF (unigrams + bigrams) on cleaned text
- **Models compared:** Multinomial Naive Bayes vs Logistic Regression
- **Result (20% unseen test set):** ~98.8% accuracy, 97.6% spam precision, 93% spam recall (Naive Bayes)

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python spam_filter.py train                       # trains, evaluates, saves model + charts
python spam_filter.py predict "Free prize! Call 09061701461 now"
python spam_filter.py interactive                 # type messages live
```

## Project structure
```
spam_filter.py     main code (train / predict / interactive)
data/sms.tsv       dataset (label <tab> message)
model/             saved trained model (created by `train`)
outputs/           confusion matrix, comparison chart, results.csv
```

## How it works
1. Load the data, remove duplicates and empty rows.
2. Clean text (lowercase, replace URLs and long numbers with tokens, strip symbols).
3. Split 80% train / 20% test (stratified, so spam ratio is preserved).
4. Convert text to TF-IDF vectors, train both models, compare Accuracy / Precision / Recall / F1.
5. Save the model with the best F1 score.

## Limitations
- Trained on English SMS from ~2005-2012; modern spam (e.g. email phishing, UPI/OTP scams) may be missed.
- Dataset is imbalanced (~13% spam), so accuracy alone is misleading; we also report precision, recall and F1.
