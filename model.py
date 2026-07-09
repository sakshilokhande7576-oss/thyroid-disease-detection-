from flask import Flask, render_template, request
from model import predict_image

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        image = request.files["image"]
        result = predict_image(image.filename)
        return result

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)