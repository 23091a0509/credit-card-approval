import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
np.random.seed(42)

NUM_APPLICANTS = 5000

income_types = ['Commercial associate', 'Pensioner', 'Working', 'State servant', 'Student']
education_types = ['Higher education', 'Secondary / secondary special', 'Incomplete higher', 'Lower secondary', 'Academic degree']
family_statuses = ['Married', 'Single / not married', 'Civil marriage', 'Separated', 'Widow']
housing_types = ['House / apartment', 'With parents', 'Municipal apartment', 'Rented apartment', 'Co-op apartment']
occupation_types = ['Laborers', 'Core staff', 'Sales staff', 'Managers', 'Drivers', 'High skill tech staff', 'Accountants', 'Medicine staff', 'Security staff', 'Cooking staff', 'Cleaning staff', 'Private service staff', 'Low-skill laborers', 'Waiters/barmen staff', 'Secretaries', 'Realty agents', 'IT staff', 'HR staff']

ids = np.arange(1, NUM_APPLICANTS + 1)
genders = np.random.choice(['M', 'F'], NUM_APPLICANTS, p=[0.4, 0.6])
own_car = np.random.choice(['Y', 'N'], NUM_APPLICANTS, p=[0.6, 0.4])
own_realty = np.random.choice(['Y', 'N'], NUM_APPLICANTS, p=[0.7, 0.3])
children = np.random.choice([0, 1, 2, 3, 4, 5], NUM_APPLICANTS, p=[0.5, 0.2, 0.15, 0.08, 0.05, 0.02])
income = np.random.exponential(scale=250000, size=NUM_APPLICANTS).clip(20000, 2000000).astype(int)
income_type = np.random.choice(income_types, NUM_APPLICANTS, p=[0.3, 0.2, 0.3, 0.15, 0.05])
education = np.random.choice(education_types, NUM_APPLICANTS, p=[0.4, 0.35, 0.15, 0.07, 0.03])
family = np.random.choice(family_statuses, NUM_APPLICANTS, p=[0.4, 0.3, 0.15, 0.1, 0.05])
housing = np.random.choice(housing_types, NUM_APPLICANTS, p=[0.5, 0.2, 0.1, 0.15, 0.05])
days_birth = np.random.randint(-20000, -7000, NUM_APPLICANTS)
days_employed = np.where(
    np.isin(income_type, ['Pensioner', 'Student']), 
    365243, 
    -np.random.randint(365, 20000, NUM_APPLICANTS)
)
flag_mobil = np.ones(NUM_APPLICANTS, dtype=int)
flag_work_phone = np.random.choice([0, 1], NUM_APPLICANTS, p=[0.4, 0.6])
flag_phone = np.random.choice([0, 1], NUM_APPLICANTS, p=[0.5, 0.5])
flag_email = np.random.choice([0, 1], NUM_APPLICANTS, p=[0.7, 0.3])
occup = np.random.choice(occupation_types, NUM_APPLICANTS)
fam_members = children + np.random.choice([1, 2], NUM_APPLICANTS, p=[0.3, 0.7])

app_df = pd.DataFrame({
    'ID': ids,
    'CODE_GENDER': genders,
    'FLAG_OWN_CAR': own_car,
    'FLAG_OWN_REALTY': own_realty,
    'CNT_CHILDREN': children,
    'AMT_INCOME_TOTAL': income,
    'NAME_INCOME_TYPE': income_type,
    'NAME_EDUCATION_TYPE': education,
    'NAME_FAMILY_STATUS': family,
    'NAME_HOUSING_TYPE': housing,
    'DAYS_BIRTH': days_birth,
    'DAYS_EMPLOYED': days_employed,
    'FLAG_MOBIL': flag_mobil,
    'FLAG_WORK_PHONE': flag_work_phone,
    'FLAG_PHONE': flag_phone,
    'FLAG_EMAIL': flag_email,
    'OCCUPATION_TYPE': occup,
    'CNT_FAM_MEMBERS': fam_members
})

app_df.to_csv('data/raw/application_record.csv', index=False)
print(f"application_record.csv created: {len(app_df)} rows")

# Calculate a credit risk probability for each applicant based on their features
min_inc = np.log1p(20000)
max_inc = np.log1p(1000000)
income_val = np.log1p(app_df['AMT_INCOME_TOTAL'])
norm_income = np.clip((income_val - min_inc) / (max_inc - min_inc), 0, 1)

age_years = -app_df['DAYS_BIRTH'] / 365.0
norm_age = np.clip((age_years - 18) / 60, 0, 1)

is_unemployed = (app_df['DAYS_EMPLOYED'] > 0).astype(int)
emp_years = np.where(is_unemployed, 0, -app_df['DAYS_EMPLOYED'] / 365.0)
norm_emp = np.clip(emp_years / 30, 0, 1)

edu_map = {
    'Higher education': 1.0,
    'Academic degree': 1.0,
    'Incomplete higher': 0.7,
    'Secondary / secondary special': 0.5,
    'Lower secondary': 0.2
}
edu_score = app_df['NAME_EDUCATION_TYPE'].map(edu_map).fillna(0.5)

suitability = (
    0.40 * norm_income +
    0.30 * norm_emp +
    0.15 * norm_age +
    0.15 * edu_score
)
# Prob of default (bad payer)
prob_bad = 1.0 - suitability
prob_bad = np.clip(prob_bad + np.random.normal(0, 0.1, NUM_APPLICANTS), 0.05, 0.95)

prob_dict = dict(zip(app_df['ID'], prob_bad))

records = []
for aid in ids:
    num_months = np.random.randint(6, 25)
    start_month = 0
    pb = prob_dict[aid]
    
    for m in range(num_months):
        month = start_month - m
        # Make the most recent month deterministic based on pb to create a clean target
        if month == 0:
            if pb > 0.5:
                status = np.random.choice(['1', '2', '3', '4', '5'], p=[0.5, 0.2, 0.15, 0.1, 0.05])
            else:
                status = np.random.choice(['C', 'X'])
        else:
            if np.random.random() < pb:
                # Bad payer behavior
                status_codes = ['0', '1', '2', '3', '4', '5']
                probs = [0.60, 0.15, 0.10, 0.08, 0.04, 0.03]
            else:
                # Good payer behavior
                status_codes = ['C', 'X', '0']
                probs = [0.6, 0.3, 0.1]
                
            status = np.random.choice(status_codes, p=probs)
            
        records.append({'ID': aid, 'MONTHS_BALANCE': month, 'STATUS': status})

cred_df = pd.DataFrame(records)
cred_df.to_csv('data/raw/credit_record.csv', index=False)
print(f"credit_record.csv created: {len(cred_df)} rows")
