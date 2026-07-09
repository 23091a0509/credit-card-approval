import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, render_template, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'cc_approval_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')
ENCODERS_PATH = os.path.join(BASE_DIR, 'model', 'encoders.pkl')
FEATURES_PATH = os.path.join(BASE_DIR, 'model', 'feature_cols.pkl')

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
encoders = joblib.load(ENCODERS_PATH)
feature_cols = joblib.load(FEATURES_PATH)

LABEL_ENCODED_COLS = ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
                      'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
                      'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE']

FLOAT_COLS = ['AMT_INCOME_TOTAL', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS',
              'AGE', 'EMPLOYMENT_DURATION_YEARS', 'CREDIT_HISTORY_LENGTH', 'PAST_DUE_COUNT']

@app.route('/')
def home():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('index.html')

    form = request.form

    input_data = {
        'CODE_GENDER': form.get('CODE_GENDER', 'M'),
        'FLAG_OWN_CAR': form.get('FLAG_OWN_CAR', 'N'),
        'FLAG_OWN_REALTY': form.get('FLAG_OWN_REALTY', 'N'),
        'CNT_CHILDREN': int(form.get('CNT_CHILDREN', 0)),
        'AMT_INCOME_TOTAL': float(form.get('AMT_INCOME_TOTAL', 0)),
        'NAME_INCOME_TYPE': form.get('NAME_INCOME_TYPE', 'Working'),
        'NAME_EDUCATION_TYPE': form.get('NAME_EDUCATION_TYPE', 'Secondary / secondary special'),
        'NAME_FAMILY_STATUS': form.get('NAME_FAMILY_STATUS', 'Single / not married'),
        'NAME_HOUSING_TYPE': form.get('NAME_HOUSING_TYPE', 'House / apartment'),
        'FLAG_WORK_PHONE': int(form.get('FLAG_WORK_PHONE', 0)),
        'FLAG_PHONE': int(form.get('FLAG_PHONE', 0)),
        'FLAG_EMAIL': int(form.get('FLAG_EMAIL', 0)),
        'OCCUPATION_TYPE': form.get('OCCUPATION_TYPE', 'Laborers'),
        'CNT_FAM_MEMBERS': int(form.get('CNT_FAM_MEMBERS', 2)),
        'AGE': int(form.get('DAYS_BIRTH', 30)),
        'EMPLOYMENT_DURATION_YEARS': int(form.get('DAYS_EMPLOYED', 5)),
        'IS_UNEMPLOYED': 1 if int(form.get('DAYS_EMPLOYED', 5)) <= 0 else 0,
        'CREDIT_HISTORY_LENGTH': int(form.get('CREDIT_HISTORY_LENGTH', 12)),
        'PAST_DUE_COUNT': int(form.get('PAST_DUE_COUNT', 0)),
        'PAST_DUE_FLAG': 1 if int(form.get('PAST_DUE_COUNT', 0)) > 0 else 0,
    }

    df = pd.DataFrame([input_data])

    for col in LABEL_ENCODED_COLS:
        if col in encoders:
            val = df[col].iloc[0]
            known = list(encoders[col].classes_)
            if val in known:
                df[col] = encoders[col].transform([val])[0]
            else:
                df[col] = 0

    df[FLOAT_COLS] = df[FLOAT_COLS].astype(float)
    df = df[feature_cols]

    scaling_cols = [c for c in FLOAT_COLS if c in feature_cols]
    df[scaling_cols] = scaler.transform(df[scaling_cols])

    prediction = model.predict(df)[0]
    proba = model.predict_proba(df)[0]
    proba_approved = round(proba[0] * 100, 1)

    details = {
        'NAME_INCOME_TYPE': input_data['NAME_INCOME_TYPE'],
        'NAME_EDUCATION_TYPE': input_data['NAME_EDUCATION_TYPE'],
        'NAME_FAMILY_STATUS': input_data['NAME_FAMILY_STATUS'],
        'EMPLOYMENT_DURATION_YEARS': input_data['EMPLOYMENT_DURATION_YEARS'],
        'AMT_INCOME_TOTAL': input_data['AMT_INCOME_TOTAL'],
    }

    return render_template('result.html', prediction=int(prediction), probability=proba_approved, details=details)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.json if request.is_json else request.form
        
        input_data = {
            'CODE_GENDER': data.get('CODE_GENDER', 'M'),
            'FLAG_OWN_CAR': data.get('FLAG_OWN_CAR', 'N'),
            'FLAG_OWN_REALTY': data.get('FLAG_OWN_REALTY', 'N'),
            'CNT_CHILDREN': int(data.get('CNT_CHILDREN', 0)),
            'AMT_INCOME_TOTAL': float(data.get('AMT_INCOME_TOTAL', 0)),
            'NAME_INCOME_TYPE': data.get('NAME_INCOME_TYPE', 'Working'),
            'NAME_EDUCATION_TYPE': data.get('NAME_EDUCATION_TYPE', 'Secondary / secondary special'),
            'NAME_FAMILY_STATUS': data.get('NAME_FAMILY_STATUS', 'Single / not married'),
            'NAME_HOUSING_TYPE': data.get('NAME_HOUSING_TYPE', 'House / apartment'),
            'FLAG_WORK_PHONE': int(data.get('FLAG_WORK_PHONE', 0)),
            'FLAG_PHONE': int(data.get('FLAG_PHONE', 0)),
            'FLAG_EMAIL': int(data.get('FLAG_EMAIL', 0)),
            'OCCUPATION_TYPE': data.get('OCCUPATION_TYPE', 'Laborers'),
            'CNT_FAM_MEMBERS': int(data.get('CNT_FAM_MEMBERS', 2)),
            'AGE': int(data.get('DAYS_BIRTH', data.get('AGE', 30))),
            'EMPLOYMENT_DURATION_YEARS': int(data.get('DAYS_EMPLOYED', data.get('EMPLOYMENT_DURATION_YEARS', 5))),
            'IS_UNEMPLOYED': 1 if int(data.get('DAYS_EMPLOYED', data.get('EMPLOYMENT_DURATION_YEARS', 5))) <= 0 else 0,
            'CREDIT_HISTORY_LENGTH': int(data.get('CREDIT_HISTORY_LENGTH', 12)),
            'PAST_DUE_COUNT': int(data.get('PAST_DUE_COUNT', 0)),
            'PAST_DUE_FLAG': 1 if int(data.get('PAST_DUE_COUNT', 0)) > 0 else 0,
        }

        df = pd.DataFrame([input_data])

        for col in LABEL_ENCODED_COLS:
            if col in encoders:
                val = df[col].iloc[0]
                known = list(encoders[col].classes_)
                if val in known:
                    df[col] = encoders[col].transform([val])[0]
                else:
                    df[col] = 0

        df[FLOAT_COLS] = df[FLOAT_COLS].astype(float)
        df = df[feature_cols]

        scaling_cols = [c for c in FLOAT_COLS if c in feature_cols]
        df[scaling_cols] = scaler.transform(df[scaling_cols])

        prediction = model.predict(df)[0]
        proba = model.predict_proba(df)[0]
        proba_approved = round(proba[0] * 100, 1)

        return jsonify({
            'status': 'success',
            'prediction': int(prediction),
            'probability': proba_approved,
            'details': {
                'NAME_INCOME_TYPE': input_data['NAME_INCOME_TYPE'],
                'NAME_EDUCATION_TYPE': input_data['NAME_EDUCATION_TYPE'],
                'NAME_FAMILY_STATUS': input_data['NAME_FAMILY_STATUS'],
                'EMPLOYMENT_DURATION_YEARS': input_data['EMPLOYMENT_DURATION_YEARS'],
                'AMT_INCOME_TOTAL': input_data['AMT_INCOME_TOTAL']
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/form')
def predict_form():
    return send_from_directory(BASE_DIR, 'index.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
