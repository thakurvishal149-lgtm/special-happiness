
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import io

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BBB Permeability Predictor",
    page_icon="🧬",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    with open("bbbp_model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# --------------------------------------------------
# MOLECULE PROCESSING
# --------------------------------------------------

def process_smiles(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None, None

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048
    )

    fingerprint = np.array(fp, dtype=np.uint8)

    molecular_info = {
        "Molecular Weight": round(Descriptors.MolWt(mol), 2),
        "LogP": round(Descriptors.MolLogP(mol), 2),
        "TPSA": round(
            rdMolDescriptors.CalcTPSA(mol), 2
        ),
        "H-Bond Donors": rdMolDescriptors.CalcNumHBD(mol),
        "H-Bond Acceptors": rdMolDescriptors.CalcNumHBA(mol),
        "Number of Atoms": mol.GetNumHeavyAtoms()
    }

    return fingerprint, molecular_info

# --------------------------------------------------
# CUSTOM HEADER
# --------------------------------------------------

st.title("🧬 BBB Permeability Prediction")
st.subheader("Machine Learning Drug Discovery Dashboard")

st.markdown("""
Predict whether a molecule is likely to cross the
**Blood-Brain Barrier (BBB)** using molecular fingerprints
and a trained machine learning model.
""")

st.divider()

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.header("1. Enter Molecular Structure")

smiles_input = st.text_area(
    "Enter SMILES",
    value="CC(=O)OC1=CC=CC=C1C(=O)O",
    height=100,
    help="Enter a valid molecular SMILES string."
)

predict_button = st.button(
    "🔍 Predict BBB Permeability",
    type="primary",
    use_container_width=True
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    if not smiles_input.strip():
        st.warning("Please enter a SMILES string.")

    else:

        fingerprint, molecular_info = process_smiles(
            smiles_input.strip()
        )

        if fingerprint is None:
            st.error("Invalid SMILES. Please check your input.")

        else:

            # Check expected model input dimensions
            expected_features = getattr(
                model, "n_features_in_", None
            )

            if expected_features != len(fingerprint):
                st.error(
                    f"Feature mismatch: model expects "
                    f"{expected_features} features, but "
                    f"the fingerprint contains {len(fingerprint)}."
                )
                st.stop()

            # Prediction
            prediction = model.predict(
                fingerprint.reshape(1, -1)
            )[0]

            probability = model.predict_proba(
                fingerprint.reshape(1, -1)
            )[0][1]

            # ------------------------------------------
            # RESULT
            # ------------------------------------------

            st.divider()
            st.header("2. Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 1:
                    st.success(
                        "BBB PERMEABLE\n\n"
                        "Predicted to CROSS the BBB"
                    )
                else:
                    st.error(
                        "BBB NON-PERMEABLE\n\n"
                        "Predicted NOT to cross the BBB"
                    )

            with col2:

                st.metric(
                    "Probability of BBB Crossing",
                    f"{probability:.2%}"
                )

                st.progress(float(probability))

            # ------------------------------------------
            # MOLECULAR INFORMATION
            # ------------------------------------------

            st.divider()
            st.header("3. Molecular Properties")

            cols = st.columns(3)

            for i, (key, value) in enumerate(
                molecular_info.items()
            ):
                with cols[i % 3]:
                    st.metric(key, value)

            # ------------------------------------------
            # DOWNLOAD REPORT
            # ------------------------------------------

            report = pd.DataFrame([{
                "SMILES": smiles_input,
                "Prediction": int(prediction),
                "BBB_Crossing_Probability": round(
                    float(probability), 4
                ),
                **molecular_info
            }])

            csv = report.to_csv(index=False)

            st.divider()

            st.download_button(
                "📥 Download Prediction Report",
                data=csv,
                file_name="bbb_prediction_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            st.info(
                "Research prototype only. Predictions are "
                "computational estimates and require experimental "
                "validation. They are not clinical conclusions."
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "BBB Permeability Prediction | Random Forest | "
    "RDKit Molecular Fingerprints"
)
