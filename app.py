# app.py
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
from datetime import datetime
import requests
import os

app = Flask(__name__)
app.secret_key = 'Add your API key here for Location services'  # Change this in production

# Global variables for ML model
model = None
scaler = None
label_encoder = None
feature_columns = None

# Database setup
def init_db():
    """Initialize the database with required tables"""
    conn = sqlite3.connect('diet_app.db')
    cursor = conn.cursor()
    
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # User recommendations history table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            age INTEGER,
            weight REAL,
            height INTEGER,
            bmi REAL,
            calories INTEGER,
            cholesterol REAL,
            blood_pressure INTEGER,
            glucose REAL,
            exercise_hours REAL,
            adherence REAL,
            imbalance_score REAL,
            gender TEXT,
            disease_type TEXT,
            severity TEXT,
            activity_level TEXT,
            dietary_restrictions TEXT,
            allergies TEXT,
            preferred_cuisine TEXT,
            region TEXT,
            food_type TEXT,
            veg_or_nonveg TEXT,
            ml_recommendation TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

def load_model():
    """Load and train the ML model"""
    global model, scaler, label_encoder, feature_columns
    try:
        df = pd.read_csv('diet_recommendations_dataset.csv')
        df.drop('Patient_ID', axis=1, inplace=True)

        categorical_cols = ['Gender', 'Disease_Type', 'Severity', 'Physical_Activity_Level',
                            'Dietary_Restrictions', 'Allergies', 'Preferred_Cuisine']
        df = pd.get_dummies(df, columns=categorical_cols)

        label_encoder = LabelEncoder()
        df['Diet_Recommendation'] = label_encoder.fit_transform(df['Diet_Recommendation'])

        X = df.drop('Diet_Recommendation', axis=1)
        y = df['Diet_Recommendation']

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)

        feature_columns = X.columns.tolist()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Running without ML model - only LLM recommendations will be available")

def get_user_by_username(username):
    """Get user by username from database"""
    conn = sqlite3.connect('diet_app.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
    user = cursor.fetchone()
    conn.close()
    return user

def create_user(username, email, password):
    """Create a new user in the database"""
    conn = sqlite3.connect('diet_app.db')
    cursor = conn.cursor()
    try:
        password_hash = generate_password_hash(password)
        cursor.execute('''
            INSERT INTO users (username, email, password_hash)
            VALUES (?, ?, ?)
        ''', (username, email, password_hash))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def save_recommendation(user_id, form_data, ml_recommendation):
    """Save recommendation to database"""
    conn = sqlite3.connect('diet_app.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO recommendations (
            user_id, age, weight, height, bmi, calories, cholesterol,
            blood_pressure, glucose, exercise_hours, adherence, imbalance_score,
            gender, disease_type, severity, activity_level, dietary_restrictions,
            allergies, preferred_cuisine, region, food_type, veg_or_nonveg,
            ml_recommendation
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        user_id, form_data['age'], form_data['weight'], form_data['height'],
        form_data['bmi'], form_data['calories'], form_data['cholesterol'],
        form_data['bp'], form_data['glucose'], form_data['exercise'],
        form_data['adherence'], form_data['imbalance'], form_data['gender'],
        form_data['disease_type'], form_data['severity'], form_data['physical_activity_level'],
        form_data['dietary_restrictions'], form_data['allergies'], form_data['preferred_cuisine'],
        form_data['region'], form_data['foodtype'], form_data['veg_or_nonveg'],
        ml_recommendation
    ))
    conn.commit()
    conn.close()
 
@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))  # First show login
    username = session.get('username', 'User')  # Get username from session
    return render_template('index.html', username=username)

@app.route('/welcome')
def welcome():
    if 'user_id' not in session:
        return redirect(url_for('login'))  # Protect welcome page
    username = session.get('username', 'User')  # Get username from session
    return render_template('welcome.html', username=username)  # Show after login
# Update login success redirect
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if not username or not password:
            flash('Username and password are required!', 'error')
            return render_template('login.html')  # Explicit return
        
        user = get_user_by_username(username)
        if user and check_password_hash(user[3], password):
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash('Login successful!', 'success')
            return redirect(url_for('welcome'))  # Redirect to welcome page
        else:
            flash('Invalid username or password!', 'error')
            return render_template('login.html')  # Explicit return
    
    # GET request
    return render_template('login.html')  # Final fallback return

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if not all([username, email, password, confirm_password]):
            flash('All fields are required!', 'error')
            return render_template('register.html')
            
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('register.html')
        
        if create_user(username, email, password):
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        else:
            flash('Username or email already exists!', 'error')
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/get_location')
def get_location():
    """Get user's current location using Google Geolocation API"""
    # This would require Google Geolocation API key
    # For now, returning a placeholder response
    return jsonify({
        'latitude': 0,
        'longitude': 0,
        'address': 'Location service not configured'
    })

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    form = request.form
    
    # Prepare input data for ML model
    input_data = {
        'Age': int(form['age']),
        'Weight_kg': float(form['weight']),
        'Height_cm': int(form['height']),
        'BMI': float(form['bmi']),
        'Daily_Caloric_Intake': int(form['calories']),
        'Cholesterol_mg/dL': float(form['cholesterol']),
        'Blood_Pressure_mmHg': int(form['bp']),
        'Glucose_mg/dL': float(form['glucose']),
        'Weekly_Exercise_Hours': float(form['exercise']),
        'Adherence_to_Diet_Plan': float(form['adherence']),
        'Dietary_Nutrient_Imbalance_Score': float(form['imbalance']),
    }

    categories = {
        'Gender': ['Male', 'Female'],
        'Disease_Type': ['Obesity', 'Diabetes', 'Hypertension', 'None'],
        'Severity': ['Mild', 'Moderate', 'Severe'],
        'Physical_Activity_Level': ['Sedentary', 'Moderate', 'Active'],
        'Dietary_Restrictions': ['None', 'Low_Sugar', 'Low_Sodium', 'Low_Fat'],
        'Allergies': ['None', 'Peanuts', 'Gluten', 'Lactose'],
        'Preferred_Cuisine': ['Italian', 'Chinese', 'Mexican', 'Indian']
    }

    for cat, values in categories.items():
        for val in values:
            input_data[f"{cat}_{val}"] = 1 if form[cat.lower()] == val else 0

    ml_diet = "ML Model not available"
    if model is not None:
        try:
            user_df = pd.DataFrame([input_data])
            user_df = user_df.reindex(columns=feature_columns, fill_value=0)
            user_scaled = scaler.transform(user_df)
            ml_pred = model.predict(user_scaled)
            ml_diet = label_encoder.inverse_transform(ml_pred)[0]
        except Exception as e:
            ml_diet = f"ML Prediction error: {str(e)}"


    # LLM recommendations
    try:
            llm_resto = ChatGroq(
                api_key="Add your API key here for LLM services",  # Change this in production
                model="llama-3.3-70b-versatile",
                temperature=0.0
            )
            prompt_template_resto = PromptTemplate(
                input_variables=['age', 'gender', 'weight', 'height', 'veg_or_nonveg',
                               'disease', 'region', 'allergics', 'foodtype'],
                template=(
                    "Diet Recommendation System:\n"
                    "I want you to provide output in the following format:\n\n"
                    "Restaurants:\n- name1 (distance)\n- name2 (distance)\n...\nOR\n- No suitable restaurants found in this region\n\n"
                    "Breakfast:\n- item1\n...\n\n"
                    "Dinner:\n- item1\n...\n\n"
                    "Workouts:\n- workout1\n...\n\n"
                    "Criteria:\nAge: {age}, Gender: {gender}, Weight: {weight} kg, Height: {height} ft, "
                    "Vegetarian: {veg_or_nonveg}, Disease: {disease}, Region: {region}, "
                    "Allergics: {allergics}, Food Preference: {foodtype}.\n\n"
                    "IMPORTANT INSTRUCTIONS:\n"
                    "1. For restaurants, ONLY include establishments that actually exist in or near the specified region.\n"
                    "2. When suggesting restaurants, ALWAYS include the distance from the specified region in parentheses.\n"
                    "3. Prioritize restaurants by distance - nearest first.\n"
                    "4. If no suitable restaurants are available within 100km, respond with '- No suitable restaurants found in this region' under Restaurants.\n"
                    "5. For cuisine-specific requests (like Japanese), search in progressively wider areas (local > nearest city > state) until options are found.\n"
                    "6. Never suggest restaurants from completely different regions unless explicitly requested."
                )
            )
            chain = prompt_template_resto | llm_resto | StrOutputParser()
            llm_response = chain.invoke({
                'age': form['age'],
                'gender': form['gender'],
                'weight': form['weight'],
                'height': int(int(form['height']) // 30.48),
                'veg_or_nonveg': form['veg_or_nonveg'],
                'disease': form['disease_type'],
                'region': form['region'],
                'allergics': form['allergies'],
                'foodtype': form['foodtype']
            })

            def clean_restaurants(text):
                if "No suitable restaurants found" in text:
                    return ["No suitable restaurants found in this region"]
                
                restaurants = []
                for line in text.strip().split("\n"):
                    if line.strip() and line.startswith("-"):
                        # Extract restaurant name and distance
                        parts = line.strip("- ").split("(")
                        if len(parts) == 2:
                            name = parts[0].strip()
                            distance = parts[1].replace(")", "").strip()
                            restaurants.append(f"{name} ({distance})")
                        else:
                            restaurants.append(line.strip("- ").strip())
                return restaurants

            def parse_section(response_text, section_name):
                """Parse a specific section from LLM response"""
                pattern = rf"{section_name}:?\s*(.*?)(?=\n[A-Za-z]+:|$)"
                match = re.search(pattern, response_text, re.DOTALL | re.IGNORECASE)
                if match:
                    content = match.group(1).strip()
                    items = []
                    for line in content.split('\n'):
                        line = line.strip()
                        if line and line.startswith('-'):
                            items.append(line.strip('- ').strip())
                    return items
                return []

            # Parse restaurants with special handling
            restaurants_raw = re.search(r"Restaurants:?\s*(.*?)(?=\n[A-Za-z]+:|$)", llm_response, re.DOTALL | re.IGNORECASE)
            restaurants = clean_restaurants(restaurants_raw.group(1)) if restaurants_raw else ["No suitable restaurants found in this region"]

            # Parse other sections
            breakfast = parse_section(llm_response, "Breakfast")
            dinner = parse_section(llm_response, "Dinner") 
            workouts = parse_section(llm_response, "Workouts?")
    except Exception as e:
        restaurants = [f"LLM Error: {str(e)}"]
        breakfast = ["Error generating recommendations"]
        dinner = ["Error generating recommendations"]
        workouts = ["Error generating recommendations"]

    # Save recommendation to database
    save_recommendation(session['user_id'], form, ml_diet)

    return render_template(
        'result.html',
        ml_diet=ml_diet,
        restaurants=restaurants,
        breakfast=breakfast,
        dinner=dinner,
        workouts=workouts
    )
@app.after_request
def after_request(response):
    """Add headers to prevent caching for sensitive pages"""
    if request.endpoint in ['welcome', 'home']:
        response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
    return response

if __name__ == '__main__':
    init_db()
    load_model()
    app.run(debug=True)