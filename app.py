from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    Pclass = int(request.form["Pclass"])
    Sex = int(request.form["Sex"])
    Age = float(request.form["Age"])
    SibSp = int(request.form["SibSp"])
    Parch = int(request.form["Parch"])
    Fare = float(request.form["Fare"])
    Embarked = int(request.form["Embarked"])

    data = pd.DataFrame([[Pclass, Sex, Age, SibSp, Parch, Fare, Embarked]],
                        columns=["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"])

    prediction = model.predict(data)[0]

    if prediction == 1:
        result = "Passenger Survived"
    else:
        result = "Passenger Did Not Survive"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)