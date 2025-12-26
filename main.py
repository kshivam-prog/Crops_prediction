import numpy as np
from flask import Flask,render_template,request
import pickle

flask_app = Flask(__name__)
model = pickle.load(open('model.pkl','rb'))
@flask_app.route('/')
def home():
    return render_template('index.html')
@flask_app.route('/predict',methods=['POST'])
def predict():
    features = [float(x) for x in request.form.values()]
    final_features = [np.array(features)]
    prediction = model.predict(final_features)
    return render_template('index.html',prediction_text='Recommended Crop is: {}'.format(prediction))
if __name__ == "__main__":
    flask_app.run(debug=True)