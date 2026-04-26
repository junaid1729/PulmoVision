# app.py
from __future__ import division, print_function
import os
import numpy as np
from PIL import Image
from flask import Flask, url_for, request, render_template, send_from_directory
from werkzeug.utils import secure_filename
from heatmap import save_and_display_gradcam, make_gradcam_heatmap
import scipy.ndimage

# Reasonable QC thresholds
THRESHOLDS = {
    'blur': 100,            # Laplacian variance; higher = sharper
    'contrast': 15,         # std of pixel intensity; higher = better contrast
    'brightness_min': 70,   # mean intensity
    'brightness_max': 180,  
    'noise': 50,            # high-frequency variance; lower = less noise
    'rotation_max': 10      # degrees deviation tolerated for orientation
}
# Flask app
app = Flask(__name__, static_url_path='')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['HEATMAP_FOLDER'] = 'heatmap'

MODEL_PATH = 'models/mobileNetV2.keras'

# Load model
from tensorflow.keras.models import load_model
model = load_model(MODEL_PATH)
print("Model loaded. Start serving...")

class_dict = {0: "Normal", 1: "Pneumonia", 2: "TB"}

# ---------------- QC FUNCTIONS ----------------
def qc_checks(img_path):
    """Run stricter QC checks for medical safety without cv2."""
    results = {}
    img = Image.open(img_path)
    img_gray = img.convert('L')
    img_array = np.array(img_gray, dtype=np.float32)

    # 1. Resolution
    results['resolution'] = img.width >= 224 and img.height >= 224

    # 2. Blur detection (variance of Laplacian using scipy)
    lap = scipy.ndimage.laplace(img_array).var()
    results['blur'] = lap >= THRESHOLDS['blur']

    # 3. Contrast check (std deviation of pixel intensities)
    results['contrast'] = np.std(img_array) >= THRESHOLDS['contrast']

    # 4. Brightness / Exposure
    mean_val = np.mean(img_array)
    results['brightness'] = THRESHOLDS['brightness_min'] <= mean_val <= THRESHOLDS['brightness_max']

    # 5. Noise detection (high-frequency variance)
    hf = img_array - scipy.ndimage.gaussian_filter(img_array, sigma=1)
    results['noise'] = np.var(hf) <= THRESHOLDS['noise']

    # 6. Orientation check
    results['orientation'] = img.width >= img.height  # standard orientation

    # 7. Overall QC
    results['qc_pass'] = all(results.values())
    return results

# ---------------- MODEL PREDICTION ----------------
def model_predict(img_path, model):
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    img_arr = np.array(img).astype('float32') / 255
    img_arr = np.expand_dims(img_arr, axis=0)
    preds = model.predict(img_arr)[0]
    prediction = sorted([(class_dict[i], round(j * 100, 2)) for i, j in enumerate(preds)],
                        reverse=True, key=lambda x: x[1])
    return prediction, img_arr

# ---------------- ROUTES ----------------
@app.route('/uploads/<filename>')
def upload_img(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded", 400
    f = request.files['file']
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(f.filename))
    f.save(file_path)

    # Run QC checks
    qc_results = qc_checks(file_path)
    qc_fail = not qc_results['qc_pass']

    if qc_fail:
        return render_template('predict.html', file_name=f.filename,
                               qc_fail=True, qc_results=qc_results)

    # Model prediction
    pred, img_arr = model_predict(file_path, model)

    # Grad-CAM
    last_conv_layer_name = "block_16_depthwise"
    heatmap = make_gradcam_heatmap(img_arr, model, last_conv_layer_name)
    fname = save_and_display_gradcam(file_path, heatmap)

    return render_template('predict.html', file_name=f.filename,
                           qc_fail=False, result=pred, heatmap_file=fname,
                           qc_results=qc_results)

if __name__ == '__main__':
    app.run(debug=True, host="localhost", port=8080)
