"""
Shared feature-engineering pipeline for Healthcare Provider Fraud Detection.
Used by both the model training script and the Streamlit app so that
train-time and inference-time feature logic never drift apart.
"""
import pandas as pd

CHRONIC_PREFIX = "ChronicCond_"


def clean_beneficiary(ben: pd.DataFrame):
    ben = ben.copy()
    ben['DOB'] = pd.to_datetime(ben['DOB'], errors='coerce')
    ben['DOD'] = pd.to_datetime(ben['DOD'], errors='coerce')
    ref_date = pd.Timestamp('2009-12-01')
    ben['Age'] = ((ben['DOD'].fillna(ref_date) - ben['DOB']).dt.days / 365.25).round()
    ben['IsDead'] = ben['DOD'].notna().astype(int)
    ben['RenalDiseaseIndicator'] = (
        ben['RenalDiseaseIndicator'].astype(str).replace({'Y': 1, '0': 0}).astype(int)
    )
    chronic_cols = [c for c in ben.columns if c.startswith(CHRONIC_PREFIX)]
    for c in chronic_cols:
        ben[c] = ben[c].replace({2: 0})
    ben['ChronicConditionCount'] = ben[chronic_cols].sum(axis=1)
    return ben, chronic_cols


def build_claims(inp: pd.DataFrame, outp: pd.DataFrame, ben: pd.DataFrame):
    inp = inp.copy(); outp = outp.copy()
    inp['ClaimType'] = 'Inpatient'
    outp['ClaimType'] = 'Outpatient'

    for df in (inp, outp):
        df['ClaimStartDt'] = pd.to_datetime(df['ClaimStartDt'])
        df['ClaimEndDt'] = pd.to_datetime(df['ClaimEndDt'])
        df['ClaimDuration'] = (df['ClaimEndDt'] - df['ClaimStartDt']).dt.days + 1

    inp['AdmissionDt'] = pd.to_datetime(inp['AdmissionDt'])
    inp['DischargeDt'] = pd.to_datetime(inp['DischargeDt'])
    inp['AdmitDuration'] = (inp['DischargeDt'] - inp['AdmissionDt']).dt.days + 1
    outp['AdmitDuration'] = 0

    common_cols = list(set(inp.columns) & set(outp.columns))
    claims = pd.concat([inp[common_cols], outp[common_cols]], axis=0, ignore_index=True)
    claims['AdmitDuration'] = claims['AdmitDuration'].fillna(0)

    diag_cols = [c for c in claims.columns if c.startswith('ClmDiagnosisCode_')]
    proc_cols = [c for c in claims.columns if c.startswith('ClmProcedureCode_')]
    claims['NumDiagnosisCodes'] = claims[diag_cols].notna().sum(axis=1)
    claims['NumProcedureCodes'] = claims[proc_cols].notna().sum(axis=1)
    claims['HasOperatingPhysician'] = claims['OperatingPhysician'].notna().astype(int)
    claims['HasOtherPhysician'] = claims['OtherPhysician'].notna().astype(int)
    claims['IsInpatient'] = (claims['ClaimType'] == 'Inpatient').astype(int)

    claims = claims.merge(ben, on='BeneID', how='left')
    return claims


def aggregate_provider(claims: pd.DataFrame, chronic_cols):
    g = claims.groupby('Provider')
    feats = pd.DataFrame(index=g.size().index)

    feats['TotalClaims'] = g.size()
    feats['TotalReimbursement'] = g['InscClaimAmtReimbursed'].sum()
    feats['AvgReimbursement'] = g['InscClaimAmtReimbursed'].mean()
    feats['MaxReimbursement'] = g['InscClaimAmtReimbursed'].max()
    feats['StdReimbursement'] = g['InscClaimAmtReimbursed'].std().fillna(0)
    feats['TotalDeductible'] = g['DeductibleAmtPaid'].sum()

    feats['NumUniquePatients'] = g['BeneID'].nunique()
    feats['ClaimsPerPatient'] = feats['TotalClaims'] / feats['NumUniquePatients']

    feats['NumUniqueAttendingPhysicians'] = g['AttendingPhysician'].nunique()
    feats['NumUniqueOperatingPhysicians'] = g['OperatingPhysician'].nunique()
    feats['PctWithOperatingPhysician'] = g['HasOperatingPhysician'].mean()
    feats['PctWithOtherPhysician'] = g['HasOtherPhysician'].mean()

    feats['PctInpatient'] = g['IsInpatient'].mean()
    feats['AvgClaimDuration'] = g['ClaimDuration'].mean()
    feats['AvgAdmitDuration'] = g['AdmitDuration'].mean()

    feats['AvgNumDiagnosisCodes'] = g['NumDiagnosisCodes'].mean()
    feats['AvgNumProcedureCodes'] = g['NumProcedureCodes'].mean()
    feats['NumUniqueDiagnosisCode1'] = g['ClmDiagnosisCode_1'].nunique()

    feats['AvgPatientAge'] = g['Age'].mean()
    feats['PctDeadPatients'] = g['IsDead'].mean()
    feats['PctRenalDisease'] = g['RenalDiseaseIndicator'].mean()
    feats['AvgChronicConditions'] = g['ChronicConditionCount'].mean()
    for c in chronic_cols:
        feats[f'Pct_{c}'] = g[c].mean()

    feats['AvgIPAnnualReimbursement'] = g['IPAnnualReimbursementAmt'].mean()
    feats['AvgOPAnnualReimbursement'] = g['OPAnnualReimbursementAmt'].mean()
    feats['AvgIPAnnualDeductible'] = g['IPAnnualDeductibleAmt'].mean()
    feats['AvgOPAnnualDeductible'] = g['OPAnnualDeductibleAmt'].mean()

    return feats.reset_index()


def build_provider_features(inp, outp, ben):
    """One-call convenience: raw inpatient/outpatient/beneficiary dfs -> provider feature table."""
    ben_clean, chronic_cols = clean_beneficiary(ben)
    claims = build_claims(inp, outp, ben_clean)
    return aggregate_provider(claims, chronic_cols)
