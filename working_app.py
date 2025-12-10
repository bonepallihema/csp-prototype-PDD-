# beautiful_app.py
from flask import Flask, request, render_template_string
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os
import base64

app = Flask(__name__)

# Class mapping
class_to_idx = {
    'Apple___Apple_scab': 0, 'Apple___Black_rot': 1, 'Apple___Cedar_apple_rust': 2,
    'Apple___healthy': 3, 'Blueberry___healthy': 4, 'Cherry_(including_sour)___Powdery_mildew': 5,
    'Cherry_(including_sour)___healthy': 6, 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': 7,
    'Corn_(maize)___Common_rust_': 8, 'Corn_(maize)___Northern_Leaf_Blight': 9, 'Corn_(maize)___healthy': 10,
    'Grape___Black_rot': 11, 'Grape___Esca_(Black_Measles)': 12, 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 13,
    'Grape___healthy': 14, 'Orange___Haunglongbing_(Citrus_greening)': 15, 'Peach___Bacterial_spot': 16,
    'Peach___healthy': 17, 'Pepper,_bell___Bacterial_spot': 18, 'Pepper,_bell___healthy': 19,
    'Potato___Early_blight': 20, 'Potato___Late_blight': 21, 'Potato___healthy': 22,
    'Raspberry___healthy': 23, 'Soybean___healthy': 24, 'Squash___Powdery_mildew': 25,
    'Strawberry___Leaf_scorch': 26, 'Strawberry___healthy': 27, 'Tomato___Bacterial_spot': 28,
    'Tomato___Early_blight': 29, 'Tomato___Late_blight': 30, 'Tomato___Leaf_Mold': 31,
    'Tomato___Septoria_leaf_spot': 32, 'Tomato___Spider_mites Two-spotted_spider_mite': 33,
    'Tomato___Target_Spot': 34, 'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 35,
    'Tomato___Tomato_mosaic_virus': 36, 'Tomato___healthy': 37
}

# Load model
print("🔄 Loading AI Model...")
model = models.efficientnet_b0(pretrained=False)
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(1280, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(p=0.3),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(256, 38)
)

checkpoint = torch.load('best_plant_disease_model.pth', map_location='cpu')
model.load_state_dict(checkpoint, strict=False)
model.eval()
print("✅ AI Model Loaded Successfully!")

# HTML Template with Modern UI
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PlantGuard AI • Smart Disease Detection</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Inter', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            color: #333;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }

        /* Header */
        .header {
            text-align: center;
            padding: 40px 20px;
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            margin-bottom: 30px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .logo {
            font-size: 3rem;
            margin-bottom: 15px;
            background: linear-gradient(135deg, #2E8B57, #3CB371);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .title {
            font-size: 2.5rem;
            font-weight: 700;
            color: #2c3e50;
            margin-bottom: 10px;
        }

        .subtitle {
            font-size: 1.2rem;
            color: #7f8c8d;
            margin-bottom: 20px;
        }

        /* Stats Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 30px 0;
        }

        .stat-card {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }

        .stat-number {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .stat-label {
            font-size: 0.9rem;
            opacity: 0.9;
        }

        /* Main Content */
        .main-content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            margin-bottom: 40px;
        }

        @media (max-width: 768px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }

        /* Upload Section */
        .upload-section {
            background: rgba(255, 255, 255, 0.95);
            padding: 40px;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .upload-area {
            border: 3px dashed #bdc3c7;
            border-radius: 15px;
            padding: 50px 20px;
            text-align: center;
            transition: all 0.3s ease;
            cursor: pointer;
            margin-bottom: 20px;
        }

        .upload-area:hover {
            border-color: #2E8B57;
            background: #f8fff9;
        }

        .upload-area.dragover {
            border-color: #2E8B57;
            background: #f0fff4;
        }

        .upload-icon {
            font-size: 4rem;
            color: #bdc3c7;
            margin-bottom: 15px;
        }

        .upload-text {
            font-size: 1.1rem;
            color: #7f8c8d;
            margin-bottom: 15px;
        }

        .file-input {
            display: none;
        }

        .upload-btn {
            background: linear-gradient(135deg, #2E8B57, #3CB371);
            color: white;
            border: none;
            padding: 15px 30px;
            font-size: 1.1rem;
            border-radius: 50px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 600;
        }

        .upload-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(46, 139, 87, 0.3);
        }

        .upload-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }

        /* Preview Section */
        .preview-section {
            background: rgba(255, 255, 255, 0.95);
            padding: 30px;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
        }

        .preview-title {
            font-size: 1.3rem;
            font-weight: 600;
            margin-bottom: 20px;
            color: #2c3e50;
        }

        .image-preview {
            width: 100%;
            max-width: 300px;
            border-radius: 15px;
            display: none;
            margin: 0 auto;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }

        /* Results Section */
        .results-section {
            background: rgba(255, 255, 255, 0.95);
            padding: 40px;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            display: none;
            margin-top: 30px;
        }

        .result-header {
            text-align: center;
            margin-bottom: 30px;
        }

        .result-icon {
            font-size: 4rem;
            margin-bottom: 15px;
        }

        .healthy { color: #27ae60; }
        .disease { color: #e74c3c; }

        .result-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }

        .result-card {
            background: #f8f9fa;
            padding: 25px;
            border-radius: 15px;
            text-align: center;
            border-left: 5px solid #2E8B57;
        }

        .result-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #2c3e50;
            margin-bottom: 5px;
        }

        .result-label {
            font-size: 0.9rem;
            color: #7f8c8d;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        /* Treatment Section */
        .treatment-section {
            background: #f8fff9;
            padding: 25px;
            border-radius: 15px;
            border-left: 5px solid #e74c3c;
            margin-top: 20px;
        }

        .treatment-title {
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 15px;
            color: #2c3e50;
        }

        .treatment-list {
            list-style: none;
        }

        .treatment-list li {
            padding: 8px 0;
            border-bottom: 1px solid #ecf0f1;
        }

        .treatment-list li:before {
            content: "•";
            color: #2E8B57;
            font-weight: bold;
            display: inline-block;
            width: 1em;
            margin-left: -1em;
        }

        /* Loading Animation */
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }

        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #2E8B57;
            border-radius: 50%;
            width: 60px;
            height: 60px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        /* Features Section */
        .features-section {
            background: rgba(255, 255, 255, 0.95);
            padding: 40px;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            border: 1px solid rgba(255, 255, 255, 0.2);
            margin-top: 30px;
        }

        .features-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 25px;
        }

        .feature-card {
            text-align: center;
            padding: 25px;
        }

        .feature-icon {
            font-size: 2.5rem;
            color: #2E8B57;
            margin-bottom: 15px;
        }

        .feature-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 10px;
            color: #2c3e50;
        }

        .feature-desc {
            color: #7f8c8d;
            font-size: 0.9rem;
        }

        /* Footer */
        .footer {
            text-align: center;
            padding: 30px;
            color: rgba(255, 255, 255, 0.8);
            font-size: 0.9rem;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="header">
            <div class="logo">
                <i class="fas fa-seedling"></i>
            </div>
            <h1 class="title">PlantGuard AI</h1>
            <p class="subtitle">Advanced Plant Disease Detection with 96.5% Accuracy</p>
            
            <!-- Stats Grid -->
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-number">96.5%</div>
                    <div class="stat-label">Accuracy</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">38</div>
                    <div class="stat-label">Diseases</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">70K+</div>
                    <div class="stat-label">Images</div>
                </div>
                <div class="stat-card">
                    <div class="stat-number">5s</div>
                    <div class="stat-label">Analysis Time</div>
                </div>
            </div>
        </div>

        <!-- Main Content -->
        <div class="main-content">
            <!-- Upload Section -->
            <div class="upload-section">
                <h2 style="margin-bottom: 20px; color: #2c3e50;">Upload Plant Image</h2>
                <p style="color: #7f8c8d; margin-bottom: 30px;">Upload a clear image of a plant leaf for instant AI analysis</p>
                
                <div class="upload-area" id="uploadArea">
                    <div class="upload-icon">
                        <i class="fas fa-cloud-upload-alt"></i>
                    </div>
                    <div class="upload-text">
                        Drag & drop your image here<br>
                        or click to browse
                    </div>
                    <input type="file" id="fileInput" class="file-input" accept="image/*">
                    <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                        <i class="fas fa-folder-open"></i> Choose Image
                    </button>
                </div>

                <div id="imagePreviewContainer" style="text-align: center;">
                    <img id="imagePreview" class="image-preview" alt="Preview">
                </div>

                <button class="upload-btn" id="analyzeBtn" style="width: 100%; margin-top: 20px;" disabled>
                    <i class="fas fa-search"></i> Analyze Disease
                </button>
            </div>

            <!-- Preview Section -->
            <div class="preview-section">
                <h3 class="preview-title">How It Works</h3>
                <div style="color: #7f8c8d; line-height: 1.6;">
                    <p><strong>1. Upload</strong> - Take a clear photo of the plant leaf</p>
                    <p><strong>2. Analyze</strong> - Our AI processes the image in seconds</p>
                    <p><strong>3. Results</strong> - Get instant diagnosis and treatment advice</p>
                    <p><strong>4. Act</strong> - Follow recommended treatment steps</p>
                </div>

                <div style="margin-top: 30px;">
                    <h4 style="margin-bottom: 15px; color: #2c3e50;">Supported Plants:</h4>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; color: #7f8c8d;">
                        <div><i class="fas fa-apple-alt"></i> Apple</div>
                        <div><i class="fas fa-pepper-hot"></i> Tomato</div>
                        <div><i class="fas fa-carrot"></i> Potato</div>
                        <div><i class="fas fa-corn"></i> Corn</div>
                        <div><i class="fas fa-grapes"></i> Grape</div>
                        <div><i class="fas fa-lemon"></i> Citrus</div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Loading Animation -->
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <h3>Analyzing Your Plant</h3>
            <p>Our AI is examining the leaf for diseases...</p>
        </div>

        <!-- Results Section -->
        <div class="results-section" id="resultsSection">
            <!-- Results will be dynamically inserted here -->
        </div>

        <!-- Features Section -->
        <div class="features-section">
            <h2 style="text-align: center; margin-bottom: 30px; color: #2c3e50;">Why Choose PlantGuard AI?</h2>
            <div class="features-grid">
                <div class="feature-card">
                    <div class="feature-icon">
                        <i class="fas fa-brain"></i>
                    </div>
                    <h3 class="feature-title">AI-Powered</h3>
                    <p class="feature-desc">Advanced deep learning model trained on 70,000+ images</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">
                        <i class="fas fa-bolt"></i>
                    </div>
                    <h3 class="feature-title">Instant Results</h3>
                    <p class="feature-desc">Get diagnoses and treatment plans in seconds</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">
                        <i class="fas fa-mobile-alt"></i>
                    </div>
                    <h3 class="feature-title">Mobile Friendly</h3>
                    <p class="feature-desc">Works perfectly on all devices and screen sizes</p>
                </div>
                <div class="feature-card">
                    <div class="feature-icon">
                        <i class="fas fa-shield-alt"></i>
                    </div>
                    <h3 class="feature-title">96.5% Accurate</h3>
                    <p class="feature-desc">Industry-leading accuracy for reliable diagnoses</p>
                </div>
            </div>
        </div>

        <!-- Footer -->
        <div class="footer">
            <p>PlantGuard AI • Powered by Deep Learning • Made with <i class="fas fa-heart" style="color: #e74c3c;"></i></p>
        </div>
    </div>

    <script>
        // DOM Elements
        const fileInput = document.getElementById('fileInput');
        const uploadArea = document.getElementById('uploadArea');
        const imagePreview = document.getElementById('imagePreview');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const loading = document.getElementById('loading');
        const resultsSection = document.getElementById('resultsSection');

        // File input change handler
        fileInput.addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    imagePreview.src = e.target.result;
                    imagePreview.style.display = 'block';
                    analyzeBtn.disabled = false;
                }
                reader.readAsDataURL(file);
            }
        });

        // Drag and drop functionality
        uploadArea.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        uploadArea.addEventListener('dragleave', function() {
            uploadArea.classList.remove('dragover');
        });

        uploadArea.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith('image/')) {
                fileInput.files = e.dataTransfer.files;
                const event = new Event('change');
                fileInput.dispatchEvent(event);
            }
        });

        // Click upload area to trigger file input
        uploadArea.addEventListener('click', function() {
            fileInput.click();
        });

        // Analyze button handler
        analyzeBtn.addEventListener('click', function() {
            const file = fileInput.files[0];
            if (!file) return;

            // Show loading, hide results
            loading.style.display = 'block';
            resultsSection.style.display = 'none';
            analyzeBtn.disabled = true;

            // Create form data
            const formData = new FormData();
            formData.append('file', file);

            // Send to server
            fetch('/predict', {
                method: 'POST',
                body: formData
            })
            .then(response => response.text())
            .then(html => {
                loading.style.display = 'none';
                resultsSection.innerHTML = html;
                resultsSection.style.display = 'block';
                analyzeBtn.disabled = false;
                
                // Smooth scroll to results
                resultsSection.scrollIntoView({ behavior: 'smooth' });
            })
            .catch(error => {
                loading.style.display = 'none';
                resultsSection.innerHTML = `
                    <div class="result-header">
                        <div class="result-icon disease">
                            <i class="fas fa-exclamation-triangle"></i>
                        </div>
                        <h2>Analysis Failed</h2>
                        <p>Please try again with a different image</p>
                    </div>
                `;
                resultsSection.style.display = 'block';
                analyzeBtn.disabled = false;
            });
        });
    </script>
</body>
</html>
'''

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"
    
    file = request.files['file']
    if file.filename == '':
        return "No file selected"
    
    try:
        # Process image
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        
        # Transform
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            predicted_idx = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_idx].item()
        
        # Get class name
        idx_to_class = {v: k for k, v in class_to_idx.items()}
        predicted_class = idx_to_class.get(predicted_idx, f"Class_{predicted_idx}")
        display_name = predicted_class.replace('___', ' - ').replace('_', ' ').title()
        
        is_healthy = 'healthy' in predicted_class.lower()
        status_icon = 'fa-check-circle' if is_healthy else 'fa-exclamation-triangle'
        status_class = 'healthy' if is_healthy else 'disease'
        status_text = 'Healthy Plant' if is_healthy else 'Disease Detected'
        status_color = '#27ae60' if is_healthy else '#e74c3c'
        
        # Treatment advice
        if is_healthy:
            treatment_html = '''
            <div style="background: #f0fff4; padding: 25px; border-radius: 15px; border-left: 5px solid #27ae60; margin-top: 20px;">
                <h3 style="color: #27ae60; margin-bottom: 15px;"><i class="fas fa-check"></i> Plant Health Tips</h3>
                <ul style="list-style: none; color: #2c3e50;">
                    <li style="padding: 8px 0; border-bottom: 1px solid #d4edda;"><i class="fas fa-tint" style="color: #3498db; margin-right: 10px;"></i> Continue regular watering schedule</li>
                    <li style="padding: 8px 0; border-bottom: 1px solid #d4edda;"><i class="fas fa-sun" style="color: #f39c12; margin-right: 10px;"></i> Ensure adequate sunlight exposure</li>
                    <li style="padding: 8px 0; border-bottom: 1px solid #d4edda;"><i class="fas fa-eye" style="color: #9b59b6; margin-right: 10px;"></i> Monitor for early signs of disease</li>
                    <li style="padding: 8px 0;"><i class="fas fa-seedling" style="color: #2E8B57; margin-right: 10px;"></i> Use balanced fertilizer as needed</li>
                </ul>
            </div>
            '''
        else:
            treatment_html = f'''
            <div style="background: #fff5f5; padding: 25px; border-radius: 15px; border-left: 5px solid #e74c3c; margin-top: 20px;">
                <h3 style="color: #e74c3c; margin-bottom: 15px;"><i class="fas fa-first-aid"></i> Treatment Plan for {display_name}</h3>
                <ul style="list-style: none; color: #2c3e50;">
                    <li style="padding: 8px 0; border-bottom: 1px solid #fed7d7;"><i class="fas fa-ban" style="color: #e74c3c; margin-right: 10px;"></i> Isolate affected plant immediately</li>
                    <li style="padding: 8px 0; border-bottom: 1px solid #fed7d7;"><i class="fas fa-leaf" style="color: #27ae60; margin-right: 10px;"></i> Remove and destroy infected leaves</li>
                    <li style="padding: 8px 0; border-bottom: 1px solid #fed7d7;"><i class="fas fa-flask" style="color: #3498db; margin-right: 10px;"></i> Apply appropriate fungicide treatment</li>
                    <li style="padding: 8px 0; border-bottom: 1px solid #fed7d7;"><i class="fas fa-wind" style="color: #9b59b6; margin-right: 10px;"></i> Improve air circulation around plant</li>
                    <li style="padding: 8px 0;"><i class="fas fa-user-md" style="color: #2c3e50; margin-right: 10px;"></i> Consult local agricultural expert if severe</li>
                </ul>
            </div>
            '''
        
        result_html = f'''
        <div class="result-header">
            <div class="result-icon {status_class}">
                <i class="fas {status_icon}"></i>
            </div>
            <h2>{status_text}</h2>
            <p>AI Analysis Complete</p>
        </div>

        <div class="result-grid">
            <div class="result-card">
                <div class="result-value">{display_name}</div>
                <div class="result-label">Diagnosis</div>
            </div>
            <div class="result-card">
                <div class="result-value">{confidence*100:.1f}%</div>
                <div class="result-label">Confidence</div>
            </div>
            <div class="result-card">
                <div class="result-value">{status_text.split()[0]}</div>
                <div class="result-label">Status</div>
            </div>
            <div class="result-card">
                <div class="result-value">#{predicted_idx}</div>
                <div class="result-label">Disease ID</div>
            </div>
        </div>

        {treatment_html}

        <div style="text-align: center; margin-top: 30px;">
            <button class="upload-btn" onclick="document.getElementById('fileInput').click()" style="margin: 5px;">
                <i class="fas fa-redo"></i> Analyze Another Image
            </button>
        </div>
        '''
        
        return result_html
        
    except Exception as e:
        return f'''
        <div class="result-header">
            <div class="result-icon disease">
                <i class="fas fa-exclamation-triangle"></i>
            </div>
            <h2>Analysis Error</h2>
            <p>Please try again with a different image</p>
            <div style="color: #7f8c8d; margin-top: 10px; font-size: 0.9rem;">
                Error: {str(e)}
            </div>
        </div>
        '''

if __name__ == '__main__':
    print("🚀 Starting PlantGuard AI Server...")
    print("🌐 Open your browser and go to: http://localhost:5000")
    print("💫 Beautiful frontend loaded successfully!")
    app.run(debug=True, port=5000)