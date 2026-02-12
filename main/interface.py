import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np

model = load_model('gender_age_detection_model.h5', custom_objects={'mae': tf.keras.metrics.MeanAbsoluteError})
gender_dict = {0: 'Male', 1: 'Female'}

def preprocess_image(image):
    image = np.array(image)   
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = cv2.resize(image, (128, 128))
    img_array = img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def predict_from_image(image_path):
    img = load_img(image_path, target_size=(128, 128), color_mode='grayscale')
    img_array = preprocess_image(img)
    gender_pred, age_pred = model.predict(img_array)  
    predicted_gender = gender_dict[round(gender_pred[0][0])]
    predicted_age = round(age_pred[0][0])
    if predicted_age < 0:
        predicted_age = 0
    elif predicted_age > 100:
        predicted_age = 100 
    print(f"Predicted Gender: {predicted_gender}, Predicted Age: {predicted_age}")
    return predicted_gender, predicted_age



def predict_from_webcam():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        img_array = preprocess_image(frame)
        gender_pred, age_pred = model.predict(img_array)
        predicted_gender = gender_dict[round(gender_pred[0][0])]
        predicted_age = round(age_pred[0][0])
        cv2.putText(frame, f"Gender: {predicted_gender}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Age: {predicted_age}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
        cv2.imshow("Webcam - Age and Gender Prediction", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def main():
    choice = input("Do you want to provide an image path (type '1') or use webcam (type '2')? ")
    if choice == '1':
        image_path = input("Enter the image path: ")
        predict_from_image(image_path)
    elif choice == '2':
        print("Using webcam to predict age and gender in real-time...")
        predict_from_webcam()
    else:
        print("Invalid input! Please enter '1' for image or '2' for webcam.")

if __name__ == '__main__':
    main()

