from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model
model = load_model("thyroid_model.h5")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    confidence = None
    patient = None
    chart_data = None

    if request.method == "POST":

        # Patient details
        patient = {
            "age": request.form["age"],
            "sex": request.form["sex"],
            "TSH": request.form["TSH"],
            "T3": request.form["T3"],
            "TT4": request.form["TT4"],
            "T4U": request.form["T4U"],
            "FTI": request.form["FTI"]
        }


        # Model input data
        data = [

            float(patient["age"]),

            1 if patient["sex"] == "M" else 0,

            0,0,0,0,0,0,0,0,
            0,0,0,0,0,0,

            1,
            float(patient["TSH"]),

            1,
            float(patient["T3"]),

            1,
            float(patient["TT4"]),

            1,
            float(patient["T4U"]),

            1,
            float(patient["FTI"]),

            0,
            0
        ]


        input_data = np.array([data])


        # Prediction
        result = model.predict(input_data, verbose=0)


        prediction_index = np.argmax(result)

        confidence = round(float(np.max(result)) * 100, 2)



        if prediction_index == 0:

            prediction = "🟢 Normal Thyroid"

        else:

            prediction = "🔴 Thyroid Disease Detected"



        # Chart data for visualization

        chart_data = {

            "TSH": patient["TSH"],
            "T3": patient["T3"],
            "TT4": patient["TT4"],
            "T4U": patient["T4U"],
            "FTI": patient["FTI"]

        }


    return render_template(

        "index.html",

        prediction=prediction,

        confidence=confidence,

        patient=patient,

        chart_data=chart_data

    )



if __name__ == "__main__":

    app.run(debug=True)