import os

import joblib
from sklearn.datasets import load_iris


# model.joblib is in the project folder, one level above app/
APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_FOLDER = os.path.dirname(APP_FOLDER)
MODEL_PATH = os.path.join(PROJECT_FOLDER, "model.joblib")

model = joblib.load(MODEL_PATH)
SPECIES_NAMES = load_iris().target_names


def predict(features):
    sample = [features]
    label = model.predict(sample)[0]
    return str(SPECIES_NAMES[label])
