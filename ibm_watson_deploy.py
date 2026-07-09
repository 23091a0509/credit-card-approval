"""
IBM Watson Machine Learning Deployment Script
------------------------------------------------
This script packages the trained model and deploys it to IBM Watson Machine Learning
for cloud-based, scalable credit card approval predictions.

Prerequisites:
  pip install ibm-watson-machine-learning

Setup:
  1. Create an IBM Cloud account (https://cloud.ibm.com)
  2. Create a Watson Machine Learning service instance
  3. Get your API key and instance ID from the service credentials
  4. Set environment variables:
     - WML_APIKEY
     - WML_LOCATION (e.g., us-south, eu-gb)
     - WML_SPACE_ID (optional - created automatically if not set)
"""

import os
import json
import joblib
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'cc_approval_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')
ENCODERS_PATH = os.path.join(BASE_DIR, 'model', 'encoders.pkl')
FEATURES_PATH = os.path.join(BASE_DIR, 'model', 'feature_cols.pkl')

# ─── Configuration ──────────────────────────────────────────────
WML_APIKEY = os.getenv('WML_APIKEY', 'your-ibm-cloud-api-key')
WML_LOCATION = os.getenv('WML_LOCATION', 'us-south')
WML_SPACE_ID = os.getenv('WML_SPACE_ID', None)
MODEL_NAME = 'Credit Card Approval Predictor'
DEPLOYMENT_NAME = 'Credit Card Approval Deployment'

# ─── Step 1: Get IAM Token ──────────────────────────────────────
def get_iam_token(apikey):
    url = 'https://iam.cloud.ibm.com/identity/token'
    headers = {'Content-Type': 'application/x-www-form-urlencoded'}
    data = f'grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey={apikey}'
    resp = requests.post(url, headers=headers, data=data)
    resp.raise_for_status()
    return resp.json()['access_token']

# ─── Step 2: Package model artifacts ────────────────────────────
def package_model():
    output_dir = os.path.join(BASE_DIR, 'model', 'deployment')
    os.makedirs(output_dir, exist_ok=True)

    artifacts = {}
    for name, path in [('model', MODEL_PATH), ('scaler', SCALER_PATH),
                       ('encoders', ENCODERS_PATH), ('features', FEATURES_PATH)]:
        with open(path, 'rb') as f:
            artifacts[name] = f.read()

    archive_path = os.path.join(output_dir, 'cc_approval_model.tar.gz')
    import tarfile
    with tarfile.open(archive_path, 'w:gz') as tar:
        for name, data in artifacts.items():
            import io
            info = tarfile.TarInfo(name=f'{name}.pkl')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    print(f'Model packaged: {archive_path}')
    return archive_path

# ─── Step 3: Create or get deployment space ─────────────────────
def get_or_create_space(token):
    wml_url = f'https://{WML_LOCATION}.ml.cloud.ibm.com'
    headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}

    if WML_SPACE_ID:
        print(f'Using existing space: {WML_SPACE_ID}')
        return WML_SPACE_ID

    resp = requests.get(f'{wml_url}/ml/v4/spaces', headers=headers)
    resp.raise_for_status()
    spaces = resp.json().get('resources', [])
    for space in spaces:
        if space['entity']['name'] == 'credit-card-approval-space':
            print(f'Found existing space: {space["metadata"]["id"]}')
            return space['metadata']['id']

    payload = {
        'name': 'credit-card-approval-space',
        'description': 'Space for Credit Card Approval Prediction model'
    }
    resp = requests.post(f'{wml_url}/ml/v4/spaces', headers=headers, json=payload)
    resp.raise_for_status()
    space_id = resp.json()['metadata']['id']
    print(f'Created new space: {space_id}')
    return space_id

# ─── Step 4: Upload model ───────────────────────────────────────
def upload_model(token, space_id):
    wml_url = f'https://{WML_LOCATION}.ml.cloud.ibm.com'
    headers = {'Authorization': f'Bearer {token}'}

    archive_path = package_model()
    model_meta = {
        'name': MODEL_NAME,
        'description': 'Logistic Regression model for credit card approval prediction',
        'type': 'scikit-learn_1.1',
        'runtime': {'name': 'python', 'version': '3.11'}
    }

    files = {
        'model': ('model.tar.gz', open(archive_path, 'rb'), 'application/gzip'),
        'model_metadata': (None, json.dumps(model_meta), 'application/json')
    }
    resp = requests.post(
        f'{wml_url}/ml/v4/models?space_id={space_id}',
        headers=headers,
        files=files
    )
    resp.raise_for_status()
    model_id = resp.json()['metadata']['id']
    print(f'Model uploaded: {model_id}')
    return model_id

# ─── Step 5: Deploy model ───────────────────────────────────────
def deploy_model(token, space_id, model_id):
    wml_url = f'https://{WML_LOCATION}.ml.cloud.ibm.com'
    headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}

    payload = {
        'name': DEPLOYMENT_NAME,
        'description': 'Online deployment for real-time credit card approval predictions',
        'online': {}
    }
    resp = requests.post(
        f'{wml_url}/ml/v4/deployments?space_id={space_id}&model_id={model_id}',
        headers=headers,
        json=payload
    )
    resp.raise_for_status()
    deployment_id = resp.json()['metadata']['id']
    print(f'Deployment created: {deployment_id}')
    return deployment_id

# ─── Step 6: Score a prediction ─────────────────────────────────
def score(token, space_id, deployment_id, input_data):
    wml_url = f'https://{WML_LOCATION}.ml.cloud.ibm.com'
    headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}

    payload = {
        'input_data': [{
            'fields': list(input_data.keys()),
            'values': [list(input_data.values())]
        }]
    }
    resp = requests.post(
        f'{wml_url}/ml/v4/deployments/{deployment_id}/predictions?space_id={space_id}',
        headers=headers,
        json=payload
    )
    resp.raise_for_status()
    return resp.json()

# ─── Main ────────────────────────────────────────────────────────
def main():
    print('IBM Watson ML Deployment Script')
    print('=' * 50)
    print()

    if WML_APIKEY == 'your-ibm-cloud-api-key':
        print('ERROR: Set your WML_APIKEY environment variable.')
        print('  $env:WML_APIKEY = "your-actual-api-key"')
        print('  or replace the value in this script.')
        return

    token = get_iam_token(WML_APIKEY)
    print('1. IAM Token obtained')

    space_id = get_or_create_space(token)
    print('2. Deployment space ready')

    model_id = upload_model(token, space_id)
    print('3. Model uploaded')

    deployment_id = deploy_model(token, space_id, model_id)
    print('4. Model deployed')
    print(f'\nScoring endpoint ready! Use deployment_id: {deployment_id}')

    print('\nExample score request:')
    print('-' * 40)
    sample = {
        'CODE_GENDER': 1, 'FLAG_OWN_CAR': 1, 'FLAG_OWN_REALTY': 1,
        'CNT_CHILDREN': 0, 'AMT_INCOME_TOTAL': 500000.0,
        'NAME_INCOME_TYPE': 4, 'NAME_EDUCATION_TYPE': 1,
        'NAME_FAMILY_STATUS': 1, 'NAME_HOUSING_TYPE': 1,
        'FLAG_WORK_PHONE': 1, 'FLAG_PHONE': 1, 'FLAG_EMAIL': 1,
        'OCCUPATION_TYPE': 7, 'CNT_FAM_MEMBERS': 2,
        'AGE': 35, 'EMPLOYMENT_DURATION_YEARS': 10,
        'IS_UNEMPLOYED': 0, 'CREDIT_HISTORY_LENGTH': 24,
        'PAST_DUE_COUNT': 0, 'PAST_DUE_FLAG': 0
    }
    print('Input:', json.dumps(sample, indent=2))
    print('\nThen call score(token, space_id, deployment_id, sample)')

if __name__ == '__main__':
    main()
