import streamlit as st
import numpy as np
import joblib

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors

# --------------------------------
# Load trained model and scaler
# --------------------------------
model = joblib.load("/content/best_model (1).pkl")
scaler = joblib.load("/content/scaler (2).pkl")

# --------------------------------
# Generate 2053 training features
# --------------------------------
def smiles_to_features(smiles):

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    # 2048 Morgan fingerprints
    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=2, nBits=2048
    )

    fingerprint = np.array(fp, dtype=np.float32)

    # Five molecular descriptors
    descriptors = np.array([[
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        rdMolDescriptors.CalcTPSA(mol)
    ]], dtype=np.float32)

        # Debug information
    st.write("Scaler fitted:", hasattr(scaler, "mean_"))
    st.write("Descriptor shape:", descriptors.shape)
    st.write("Scaler features:", scaler.n_features_in_)

    # Scale descriptors
    scaled_descriptors = scaler.transform(descriptors)[0]


    # Combine fingerprints + descriptors
    features = np.concatenate([
        fingerprint,
        scaled_descriptors
    ])

    return features.reshape(1, -1)


# --------------------------------
# Streamlit interface
# --------------------------------
st.title("Drug Discovery ML Demo")

st.subheader("Blood-Brain Barrier Permeability Predictor")

st.write(
    "Enter a molecule SMILES to predict "
    "whether it crosses the Blood-Brain Barrier."
)

# SMILES input
smiles_input = st.text_input(
    "Enter SMILES",
    value="CC(=O)OC1=CC=CC=C1C(=O)O"
)

# --------------------------------
# Prediction
# --------------------------------
if st.button("Predict"):

    features = smiles_to_features(smiles_input)

    if features is None:

        st.error("Invalid SMILES! Please check.")

    else:

        # Confirm feature count
        if features.shape[1] != 2053:
            st.error("Feature mismatch! Expected 2053 features.")

        else:

            prediction = model.predict(features)[0]

            probability = model.predict_proba(features)[0][1]

            if prediction == 1:

                st.success(
                    "YES – This molecule is predicted to CROSS "
                    "the Blood-Brain Barrier."
                )

            else:

                st.error(
                    "NO – This molecule is predicted NOT to CROSS "
                    "the Blood-Brain Barrier."
                )

            st.progress(float(probability))

            st.write(
                f"Predicted probability of crossing BBB: "
                f"**{probability:.1%}**"
            )

            st.info(
                "Model: Gradient Boosting | "
                "Features: 2048 Morgan fingerprints + "
                "5 scaled molecular descriptors"
            )

            st.caption(
                "This is an experimental ML prediction, "
                "not a clinically validated result."
            )
