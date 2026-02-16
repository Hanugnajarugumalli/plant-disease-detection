from flask import Flask, request, render_template, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from pymongo import MongoClient
import os
from functools import wraps
import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'
app.template_folder = 'templates'

# MongoDB setup
client = MongoClient('mongodb://localhost:27017/')
db = client['plant_disease_db']
users_collection = db['users']

MODEL_PATH = r'D:\Ai\pragati\cap1\cap\model\saved_model.h5'
model = tf.keras.models.load_model(MODEL_PATH)

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'JPG'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Preprocess image
def preprocess_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (224, 224))
    image = img_to_array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# Disease list and info
DISEASE_LIST = [
 "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy"
]

DISEASE_INFO = {
    'Apple___Apple_scab': {
        'precautions': [
            'Remove and destroy infected leaves',
            'Maintain good air circulation',
            'Avoid overhead irrigation',
            'Clean up fallen leaves in autumn'
        ],
        'medicines': [
            'Captan fungicide',
            'Myclobutanil',
            'Sulfur-based fungicides',
            'Copper-based fungicides'
        ]
    },
    'Apple___Cedar_apple_rust': {
        'precautions': [
            'Remove nearby cedar trees if possible',
            'Prune affected branches',
            'Improve air circulation',
            'Clean fallen debris'
        ],
        'medicines': [
            'Propiconazole',
            'Mancozeb',
            'Chlorothalonil',
            'Fungicides with Myclobutanil'
        ]
    },
    'Apple___Black_rot': {
        'precautions': [
            'Prune out dead or diseased wood',
            'Remove mummified fruits',
            'Maintain tree vigor',
            'Ensure proper drainage'
        ],
        'medicines': [
            'Captan',
            'Thiophanate-methyl',
            'Copper hydroxide',
            'Strobilurin fungicides'
        ]
    },
    'Apple___healthy': {
        'precautions': [
            'Regular pruning',
            'Proper irrigation',
            'Balanced fertilization',
            'Regular monitoring'
        ],
        'medicines': [
            'Preventive fungicides',
            'Balanced fertilizers',
            'Calcium supplements',
            'Micronutrient sprays'
        ]
    },
    'Cherry_(including_sour)___Powdery_mildew': {
        'precautions': [
            'Improve air circulation',
            'Avoid overhead watering',
            'Prune dense foliage',
            'Remove infected parts'
        ],
        'medicines': [
            'Potassium bicarbonate',
            'Sulfur fungicides',
            'Neem oil',
            'Trifloxystrobin'
        ]
    },
    'Cherry_(including_sour)___healthy': {
        'precautions': [
            'Regular pruning',
            'Proper spacing',
            'Good sanitation',
            'Balanced watering'
        ],
        'medicines': [
            'Preventive copper spray',
            'General purpose fungicide',
            'Balanced fertilizers',
            'Growth promoters'
        ]
    }
}

# District-specific precautions for Andhra Pradesh
DISTRICT_PRECAUTIONS = {
    'anantapur': {
        'precautions': [
            'Regular soil moisture monitoring due to arid climate',
            'Use drought-resistant crop varieties',
            'Implement drip irrigation systems',
            'Monitor for early signs of pest infestation'
        ]
    },
    'chittoor': {
        'precautions': [
            'Regular pruning of fruit trees',
            'Monitor for citrus greening disease',
            'Implement proper drainage systems',
            'Use organic mulching techniques'
        ]
    },
    'east_godavari': {
        'precautions': [
            'Regular water level monitoring',
            'Implement flood-resistant farming practices',
            'Monitor for rice blast disease',
            'Use proper crop rotation techniques'
        ]
    },
    'guntur': {
        'precautions': [
            'Monitor for chilli plant virus',
            'Implement proper spacing between crops',
            'Use disease-resistant chilli varieties',
            'Regular soil testing for nutrient levels'
        ]
    },
    'kadapa': {
        'precautions': [
            'Implement water conservation techniques',
            'Use drought-resistant groundnut varieties',
            'Monitor for early signs of fungal diseases',
            'Practice proper crop rotation'
        ]
    },
    'krishna': {
        'precautions': [
            'Monitor for rice blast disease',
            'Implement proper water management',
            'Use disease-resistant paddy varieties',
            'Regular field monitoring for pests'
        ]
    },
    'kurnool': {
        'precautions': [
            'Implement water conservation methods',
            'Use drought-resistant crop varieties',
            'Monitor for early signs of pest infestation',
            'Practice proper soil management'
        ]
    },
    'nellore': {
        'precautions': [
            'Monitor for rice diseases',
            'Implement proper water management',
            'Use disease-resistant varieties',
            'Regular field monitoring'
        ]
    },
    'prakasam': {
        'precautions': [
            'Monitor for cotton diseases',
            'Implement proper irrigation systems',
            'Use disease-resistant varieties',
            'Regular pest monitoring'
        ]
    },
    'srikakulam': {
        'precautions': [
            'Monitor for cashew diseases',
            'Implement proper drainage systems',
            'Use disease-resistant varieties',
            'Regular pruning practices'
        ]
    },
    'visakhapatnam': {
        'precautions': [
            'Monitor for coffee leaf rust',
            'Implement proper shade management',
            'Use disease-resistant varieties',
            'Regular pruning and maintenance'
        ]
    },
    'vizianagaram': {
        'precautions': [
            'Monitor for rice diseases',
            'Implement proper water management',
            'Use disease-resistant varieties',
            'Regular field monitoring'
        ]
    },
    'west_godavari': {
        'precautions': [
            'Monitor for rice diseases',
            'Implement proper water management',
            'Use disease-resistant varieties',
            'Regular field monitoring'
        ]
    }
}

# District coordinates (approximate center points)
DISTRICT_COORDINATES = {
    'anantapur': {'lat': 14.6819, 'lng': 77.6006},
    'chittoor': {'lat': 13.2156, 'lng': 79.0944},
    'east_godavari': {'lat': 16.9333, 'lng': 82.2167},
    'guntur': {'lat': 16.3008, 'lng': 80.4428},
    'kadapa': {'lat': 14.4667, 'lng': 78.8167},
    'krishna': {'lat': 16.1667, 'lng': 80.6000},
    'kurnool': {'lat': 15.8333, 'lng': 78.0500},
    'nellore': {'lat': 14.4500, 'lng': 79.9833},
    'prakasam': {'lat': 15.5000, 'lng': 79.5000},
    'srikakulam': {'lat': 18.3000, 'lng': 83.9000},
    'visakhapatnam': {'lat': 17.6868, 'lng': 83.2185},
    'vizianagaram': {'lat': 18.1167, 'lng': 83.4167},
    'west_godavari': {'lat': 16.7000, 'lng': 81.1000}
}

def get_nearest_district(lat, lng):
    """Find the nearest district based on coordinates"""
    min_distance = float('inf')
    nearest_district = None
    
    for district, coords in DISTRICT_COORDINATES.items():
        # Simple Euclidean distance calculation
        distance = ((lat - coords['lat'])**2 + (lng - coords['lng'])**2)**0.5
        if distance < min_distance:
            min_distance = distance
            nearest_district = district
    
    return nearest_district

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        
        if users_collection.find_one({'username': username}):
            flash('Username already exists')
            return redirect(url_for('register'))
        
        user_data = {
            'username': username,
            'password': generate_password_hash(password),
            'email': email
        }
        users_collection.insert_one(user_data)
        flash('Registration successful! Please login.')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = users_collection.find_one({'username': username})
        
        if user and check_password_hash(user['password'], password):
            session['username'] = username
            return redirect(url_for('upload'))
        else:
            flash('Invalid username or password')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('home'))

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    result = None
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                image = preprocess_image(filepath)
                predictions = model.predict(image)
                disease_class = DISEASE_LIST[np.argmax(predictions)]
                
                result = {
                    'disease_class': disease_class,
                    'info': DISEASE_INFO[disease_class]
                }
            
            except Exception as e:
                flash(f'Error processing image: {str(e)}')
                return redirect(request.url)
    
    return render_template('upload.html', result=result)

@app.route('/get_location', methods=['POST'])
def get_location():
    """Handle location data from client"""
    data = request.get_json()
    lat = data.get('latitude')
    lng = data.get('longitude')
    
    if lat and lng:
        district = get_nearest_district(lat, lng)
        return jsonify({
            'district': district,
            'precautions': DISTRICT_PRECAUTIONS[district]['precautions']
        })
    return jsonify({'error': 'Location data not provided'}), 400

if __name__ == '__main__':
    app.run(debug=True)
