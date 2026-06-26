from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
import os
import json

app = Flask(__name__, template_folder='templates')
csv_path = 'car_price_dataset_1000.csv'
if os.path.exists(csv_path):
    k = pd.read_csv(csv_path)
    
    x = k[['Year', 'Kms_Driven']]
    y = k['Selling_Price']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
    model = LinearRegression()
    model.fit(x_train, y_train)
else:
    print(f"Warning: {csv_path} not found. Model will not be trained.")
    model = None

@app.route('/')
def home():
    return render_template('index1.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded. CSV file missing.'})
    
    try:
        year = int(request.form.get('year', 0))
        km = int(request.form.get('km', 0))
        
        if year <= 0 or km < 0:
            return jsonify({'success': False, 'error': 'Invalid input values'})
        
        car = [[year, km]]
        prediction = model.predict(car)[0]
        accuracy = model.score(x_test, y_test)
        
        return jsonify({
            'success': True, 
            'price': round(prediction, 2),
            'accuracy': round(accuracy * 100, 2),
            'year': year,
            'km': km
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=False, host='localhost', port=5001)