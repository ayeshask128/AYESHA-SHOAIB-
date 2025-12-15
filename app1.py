from flask import Flask, request, render_template_string
import joblib

app = Flask(__name__)

# Load your trained model
model = joblib.load("salary_prediction_model.pkl")

# Default values for the other 6 features
DEFAULT_FEATURES = [0, 0, 0, 0, 0, 0]  # Replace with average values if you want better predictions

# Home route with form
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        # Get values from form (4 main features)
        experience = float(request.form.get("experience", 0))
        education = float(request.form.get("education", 0))
        job_role = float(request.form.get("job_role", 0))
        location = float(request.form.get("location", 0))

        # Combine with default features to match model input (total 10 features)
        features = [experience, education, job_role, location] + DEFAULT_FEATURES

        # Predict salary
        prediction = model.predict([features])
        return f"<h2>Predicted Salary: ${prediction[0]:,.0f}</h2>"

    # Simple HTML form
    html_form = """
    <h1>Salary Prediction</h1>
    <form method="post">
        Experience (years): <input type="number" step="0.1" name="experience"><br>
        Education Level (encoded): <input type="number" step="0.1" name="education"><br>
        Job Role (encoded): <input type="number" step="0.1" name="job_role"><br>
        Location (encoded): <input type="number" step="0.1" name="location"><br>
        <input type="submit" value="Predict">
    </form>
    """
    return render_template_string(html_form)

# Run the app
if __name__ == "__main__":
    # Open browser automatically on localhost:5000
    print("Open your browser and go to http://127.0.0.1:5000/")
    app.run(debug=True, use_reloader=False)
