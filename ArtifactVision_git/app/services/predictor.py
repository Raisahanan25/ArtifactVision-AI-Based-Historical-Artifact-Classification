
import joblib
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------
# 2. ARTIFACT PREDICTOR
# --------------------------------------------------

class ArtifactPredictor:

    def __init__(self):

        # Load trained models
        self.culture_model = joblib.load(
            MODEL_DIR / "culture_classification_model.pkl"
        )

        self.period_model = joblib.load(
            MODEL_DIR / "historical_period_model.pkl"
        )

        self.geography_model = joblib.load(
            MODEL_DIR / "geographical_classification_model.pkl"
        )

        self.region_model = joblib.load(
            MODEL_DIR / "regional_classification_model_v2.pkl"
        )

    # --------------------------------------------------
    # 3. PREDICTION FUNCTION
    # --------------------------------------------------

    def predict(self, artifact):

        # 1. Culture classification

        culture_text = (
            "Object Name: " + str(artifact["Object Name"]) +
            " Title: " + str(artifact["Title"]) +
            " Medium: " + str(artifact["Medium"]) +
            " Dimensions: " + str(artifact["Dimensions"]) +
            " Classification: " + str(artifact["Classification"]) +
            " Department: " + str(artifact["Department"]) +
            " Object Date: " + str(artifact["Object Date"])
        )

        culture_prediction = self.culture_model.predict(
            [culture_text]
        )[0]

        # 2. Historical period classification

        period_input = pd.DataFrame([{
            "Object Name": artifact["Object Name"],
            "Medium": artifact["Medium"],
            "Classification": artifact["Classification"],
            "Department": artifact["Department"],
            "Culture": culture_prediction,
            "Artist Nationality": artifact["Artist Nationality"]
        }])

        period_prediction = self.period_model.predict(
            period_input
        )[0]

        # 3. Broad geographical classification

        geography_input = pd.DataFrame([{
            "Culture": culture_prediction,
            "Object Name": artifact["Object Name"],
            "Medium": artifact["Medium"],
            "Classification": artifact["Classification"]
        }])

        geography_prediction = self.geography_model.predict(
            geography_input
        )[0]

        # 4. Detailed regional classification

        regional_text = " ".join([
            str(artifact["Object Name"]),
            str(artifact["Title"]),
            str(artifact["Medium"]),
            str(artifact["Department"]),
            str(period_prediction),
            str(culture_prediction),
            str(artifact["Object Date"])
        ])

        region_prediction = self.region_model.predict(
            [regional_text]
        )[0]

        # 5. Return all predictions

        return {
            "Culture": culture_prediction,
            "Historical Period": period_prediction,
            "Geographical Region": geography_prediction,
            "Detailed Region": region_prediction
        }
