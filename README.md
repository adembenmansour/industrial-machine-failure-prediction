# Industrial Machine Failure Prediction
## 🚀 Live Demo

[Click here to try the application]([YOUR_STREAMLIT_URL](https://industrial-machine-failure-prediction-enmi7y9fusfzwfhcrmjdzm.streamlit.app/))

## Project Overview

This project uses Machine Learning to predict potential industrial machine failures based on operational data.

It includes a Random Forest model and an interactive Streamlit dashboard to analyze machine conditions and display failure predictions.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest
- SMOTE
- Streamlit
- Plotly
- Joblib

## Dataset

- Total records: 10,000
- Failure cases: 339
- Failure rate: 3.39%
- Training samples: 8,000
- Testing samples: 2,000

The dataset is imbalanced, so SMOTE was used during model training to help address the class imbalance.

## Machine Learning Model

A Random Forest classifier was trained to identify potential machine failures.

The trained model and its feature configuration are saved as `.pkl` files and loaded by the Streamlit application.

## Dashboard Features

- Interactive industrial monitoring dashboard
- Machine failure prediction
- Prediction probability display
- Data visualization using Plotly
- User-friendly interface

## Project Structure

```text
Industrial_Machine_Prediction/
│
├── .streamlit/
├── app.py
├── model_columns.pkl
├── random_forest_model.pkl
├── requirements.txt
└── README.md
```

## Run Locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Author

**Adem Ben Mansour**

Master's Student in Network Engineering  
Tunisia
