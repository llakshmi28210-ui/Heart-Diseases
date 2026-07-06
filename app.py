from flask import Flask, render_template, request, redirect, url_for, session, g
import numpy as np
import joblib
import sqlite3

app = Flask(__name__)
app.secret_key = "your_secret_key"  # Needed for sessions

# Database configuration
DATABASE = "users.db"

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exception):
    db = g.pop("db", None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    cursor = db.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    db.commit()

# Load trained model
model = joblib.load("model.pkl")

@app.route("/")
def home():
    if "username" in session:
        # Changed template from home.html to home1.html
        return render_template("home1.html", username=session["username"])
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        db = get_db()
        cursor = db.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
        user = cursor.fetchone()

        if user:
            session["username"] = username
            return redirect(url_for("home"))
        else:
            return render_template("login.html", error="Invalid credentials")

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        db = get_db()
        cursor = db.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        existing_user = cursor.fetchone()

        if existing_user:
            return render_template("register.html", error="User already exists")

        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
        db.commit()
        return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/logout")
def logout():
    session.pop("username", None)
    return redirect(url_for("login"))

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "username" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        # Collect patient data
        features = [
            float(request.form["age"]),
            float(request.form["sex"]),
            float(request.form["cp"]),
            float(request.form["trestbps"]),
            float(request.form["chol"]),
            float(request.form["fbs"]),
            float(request.form["restecg"]),
            float(request.form["thalach"]),
            float(request.form["exang"]),
            float(request.form["oldpeak"]),
            float(request.form["slope"]),
            float(request.form["ca"]),
            float(request.form["thal"]),
        ]
        patient_data = np.array([features])
        prediction = model.predict(patient_data)
        probability = model.predict_proba(patient_data)
        risk_percentage = probability[0][1] * 100

        if prediction[0] == 1:
            result = f"Heart Disease Detected (Risk: {risk_percentage:.2f} %)"
        else:
            result = f"No Heart Disease (Risk: {risk_percentage:.2f} %)"

        return render_template("result.html", result=result)

    return render_template("predict.html")

if __name__ == "__main__":
    with app.app_context():
        init_db()  # Ensure database and table exist
    app.run(debug=True)
