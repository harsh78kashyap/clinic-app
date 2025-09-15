import os
from flask import Flask, request, render_template, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import numpy as np

# --- APP CONFIGURATION ---
basedir = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__)
app.config['SECRET_KEY'] = 'a-very-secret-key-that-you-should-change'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'clinic.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# --- DATABASE AND LOGIN MANAGER SETUP ---
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"

# --- LOAD ML MODELS ---
model = joblib.load('patient_deterioration_model.joblib')
scaler = joblib.load('scaler.joblib')

# --- DATABASE MODELS ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(150), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    heart_rate = db.Column(db.Float, nullable=False)
    systolic_bp = db.Column(db.Float, nullable=False)
    respiratory_rate = db.Column(db.Float, nullable=False)
    spo2 = db.Column(db.Float, nullable=False)
    lactate = db.Column(db.Float, nullable=False)
    age = db.Column(db.Integer, nullable=False)
    prediction = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.String(20), nullable=False)
    timestamp = db.Column(db.DateTime, default=db.func.current_timestamp())

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- AUTHENTICATION & REGISTRATION ROUTES ---
@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        if password != confirm_password:
            flash('Passwords do not match.', 'error')
            return redirect(url_for('register'))
        user_exists = User.query.filter_by(username=username).first()
        if user_exists:
            flash('Username already exists. Please choose another.', 'error')
            return redirect(url_for('register'))
        new_user = User(username=username)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash('Account created successfully! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'error')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# --- MAIN APPLICATION ROUTES ---
@app.route('/')
@login_required
def dashboard():
    patients = Patient.query.order_by(Patient.timestamp.desc()).all()
    high_risk_count = sum(1 for p in patients if 'High Risk' in p.prediction)
    low_risk_count = len(patients) - high_risk_count
    return render_template('index.html', patients=patients, high_risk_count=high_risk_count, low_risk_count=low_risk_count)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if request.method == 'POST':
        features = {
            'heart_rate': float(request.form['heart_rate']),
            'systolic_bp': float(request.form['systolic_bp']),
            'respiratory_rate': float(request.form['respiratory_rate']),
            'spo2': float(request.form['spo2']),
            'lactate': float(request.form['lactate']),
            'age': int(request.form['age'])
        }
        features_array = np.array(list(features.values())).reshape(1, -1)
        scaled_features = scaler.transform(features_array)
        prediction_code = model.predict(scaled_features)
        prediction_prob = model.predict_proba(scaled_features)
        if prediction_code[0] == 1:
            result = "High Risk"
            confidence = f"{prediction_prob[0][1]*100:.2f}%"
        else:
            result = "Low Risk / Stable"
            confidence = f"{prediction_prob[0][0]*100:.2f}%"
        new_patient = Patient(
            heart_rate=features['heart_rate'], systolic_bp=features['systolic_bp'],
            respiratory_rate=features['respiratory_rate'], spo2=features['spo2'],
            lactate=features['lactate'], age=features['age'],
            prediction=result, confidence=confidence
        )
        db.session.add(new_patient)
        db.session.commit()
        flash('New patient data recorded successfully!', 'success')
    return redirect(url_for('dashboard'))

# --- PATIENT DETAIL ROUTE ---
@app.route('/patient/<int:patient_id>')
@login_required
def patient_detail(patient_id):
    patient = Patient.query.get_or_404(patient_id)
    chart_data = [
        patient.heart_rate / 150,
        patient.systolic_bp / 200,
        patient.respiratory_rate / 40,
        patient.spo2 / 100,
        patient.lactate / 5
    ]
    return render_template('patient_detail.html', patient=patient, chart_data=chart_data)


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)