# CyberShield-AI 

AI-Based Intrusion Detection System using Machine Learning

##  Overview

CyberShield-AI is a machine learning-based intrusion detection system designed to analyze network traffic and detect potential cyber attacks.
The system compares the performance of **Random Forest** and **Logistic Regression** models to identify malicious activities in network datasets.

This project demonstrates practical application of AI in cybersecurity for anomaly detection and network protection.

---

##  Objectives

* Detect malicious network traffic using ML
* Compare performance of different ML models
* Evaluate model effectiveness using metrics
* Provide insights for real-world cybersecurity systems

---

## Models Used

* Random Forest Classifier
* Logistic Regression

---

##  Dataset

Dataset used: **CICIDS2017 Intrusion Detection Dataset**

Due to large size, dataset is not included in this repository.

Download dataset from:
https://www.unb.ca/cic/datasets/ids-2017.html

After downloading, place dataset inside:

```
project_root/data/
```

---

## Features

* Data preprocessing and feature selection
* Model training and evaluation
* Performance comparison
* Visualization of results
* Confusion matrix & ROC analysis

---

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score
* ROC Curve

---

##  Project Structure

```
CyberShield-AI/
│
├── data_preprocessing.py
├── feature_selection.py
├── model_training.py
├── evaluation.py
├── config.py
├── main.py
├── requirements.txt
├── outputs/
└── README.md
```

---

##  How to Run

### Step 1 — Clone Repository

```
git clone https://github.com/Mani7005/CyberShield-AI.git
cd CyberShield-AI
```

### Step 2 — Create Virtual Environment

```
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install Dependencies

```
pip install -r requirements.txt
```

### Step 4 — Add Dataset

Place dataset inside `data/` folder.

### Step 5 — Run Project

```
python main.py
```

---

## Results

Random Forest demonstrated higher performance in detecting complex attack patterns compared to Logistic Regression, highlighting the effectiveness of ensemble learning in cybersecurity applications.

---

##  Future Work

* Deep learning based intrusion detection
* Real-time network monitoring
* Deployment as web dashboard
* Integration with SIEM systems

---

##  Author

Rumani Dadyala
B.Tech Control & Automation

---

##  Contribution

Feel free to fork and improve this project.
