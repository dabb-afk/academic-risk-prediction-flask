# Academic Insight — Student Academic Risk Prediction

A Flask-based web application for the CS 105 Student Academic Risk Prediction project. It uses the project's existing saved Logistic Regression pipeline and prediction logic; it does not retrain or replace the model.



## Run locally (Windows PowerShell)

1. Install Python 3.12.
2. Extract this ZIP and open the project folder in PowerShell.
3. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the web application:

   ```powershell
   python app.py
   ```

6. Open http://127.0.0.1:5000 in your browser.



## Important model compatibility note

The saved model was serialized with scikit-learn 1.6.1. Keep the pinned dependency versions in `requirements.txt`; loading a scikit-learn pickle/joblib model with a different scikit-learn version can fail or produce unreliable results. Python 3.12 is specified for deployment.

## What the application includes
- Predict page with the original 13 model inputs and validation rules.
- At Risk / Not At Risk classification and estimated risk probability.
- Five strongest model-score contributions and out-of-training-range warnings.
- About page with dataset, algorithm, test metrics, confusion matrix, team, and limitations.
- Mobile-responsive layout.

## Dataset and responsible use
The source project describes `S1_student_academic_risk.csv` as a synthetic dataset of 2,500 records in a Philippine / Western Visayas context. It does not represent real students. Predictions are for educational purposes only and must not be used as the sole basis for actual academic decisions. Do not enter identifiable student information without appropriate authorization and consent.
