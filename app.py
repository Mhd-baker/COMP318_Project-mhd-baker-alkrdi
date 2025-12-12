from flask import Flask, render_template, request
from nltk.sentiment.vader import SentimentIntensityAnalyzer

app = Flask(__name__)

sia = SentimentIntensityAnalyzer()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    text = request.form["text"]
    score = sia.polarity_scores(text)

    if score["compound"] >= 0.05:
        result = "Positive 😀"
    elif score["compound"] <= -0.05:
        result = "Negative 😞"
    else:
        result = "Neutral 😐"

    return render_template("index.html", result=result, user_text=text)

if __name__ == "__main__":
    app.run(debug=True)
