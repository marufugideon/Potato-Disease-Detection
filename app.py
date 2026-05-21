import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress INFO/WARNING logs
from flask import Flask, request, render_template
import numpy as np
import tensorflow as tf

# Load the Keras model
model = tf.keras.models.load_model('Potato_Disease_Model.keras')

app = Flask(__name__)

def predict_image(img_path):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(150, 150))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Make prediction
    prediction = model.predict(img_array)

    # Get the predicted class index
    predicted_class_index = np.argmax(prediction, axis=1)[0]

    # Determine the result based on the predicted class index
    if predicted_class_index == 1:
        result = 'Early Blight Detected'
    elif predicted_class_index == 2:
        result = 'Healthy Potato'
    elif predicted_class_index == 3:
        result = 'Late Blight Detected'
    elif predicted_class_index == 0:
        result = 'This is not a potato leaf'
    else:
        result='Unknown class'

    print(f"Prediction result: {result}")
    return result

@app.route('/', methods=['GET', 'POST'])
def index():
    image_file = None
    result = None
    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                # Save the uploaded image
                image_file = file.filename
                img_path = os.path.join('static', image_file)
                file.save(img_path)
        
        # Check for prediction request
        if 'image_file' in request.form:
            image_file = request.form['image_file']
            img_path = os.path.join('static', image_file)
            result = predict_image(img_path)

    return render_template('index.html', image_file=image_file, result=result)

if __name__ == '__main__':
    app.run(debug=True)