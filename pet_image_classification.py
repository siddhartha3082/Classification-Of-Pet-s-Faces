import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

import matplotlib.image as image

import glob

import os

import cv2

images_fp="/content/drive/MyDrive/images/"

image_names=[]

image_names=[os.path.basename(file) for file in glob.glob(os.path.join(images_fp,"*.jpg"))]

image_names

labels=[' '.join(name.split('_')[:-1:])for name in image_names]

labels

def label_encode(label):

   if label == "Abyssinian": return 0

   elif label =="Bengal":return 1

   elif label =="Birman":return 2

   elif label =="Bombay":return 3

   elif label =="British Shorthair":return 4

   elif label =="Egyptian Mau":return 5

   elif label == "american bulldog":return 6

   elif label =="american pit bull terrier":return 7

   elif label =="basset hound":return 8

   elif label =="beagle":return 9

   elif label =="boxer":return 10

   elif label =="chihuahua":return 11

   elif label =="english cocker spaniel":return 12

   elif label =="english setter":return 13

   elif label =="german shorthaired":return 14

   elif label =="great pyrenees":return 15

import tensorflow as tf

from tensorflow.keras.preprocessing.image import load_img,img_to_array

features=[]

labels=[]

image_size=(224,224)

for name in image_names:

  label=' '.join(name.split('_')[:-1:])

  label_encoded=label_encode(label)

  if label_encoded !=None:

    img=load_img(os.path.join(images_fp,name))

    img=tf.image.resize_with_pad(img_to_array(img,dtype='uint8'),*image_size).numpy().astype('uint8')

    image = np.array(img)

    features.append(image)

    labels.append(label_encoded)

features

labels

features_array = np.array(features)

labels_array=np.array(labels)

labels_one_hot = pd.get_dummies(labels_array)

labels_one_hot

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(features_array,labels_one_hot,test_size=0.2,random_state=42)

X_train,X_val,y_train,y_val=train_test_split(X_train,y_train,test_size=0.25,random_state=1)

from tensorflow.keras import layers,Input,Model

from tensorflow.keras.models import Sequential

from tensorflow.keras.applications import ResNet50

from tensorflow.keras.applications.resnet50 import preprocess_input as pp_i

from tensorflow.keras.layers import RandomFlip,RandomRotation,Dense,Dropout

from tensorflow.keras.losses import CategoricalCrossentropy

from tensorflow.keras.optimizers import Adam

data_augmentation=Sequential([RandomFlip("horizontal_and_vertical"),RandomRotation(0.2)])

prediction_layer=Dense(16,activation='softmax')

resnet_model=ResNet50(include_top=False,pooling='avg',weights='imagenet')

resnet_model.trai

resnet_model.trainable=False

inputs=Input(shape=(224,224,3))

x=data_augmentation(inputs)

x=pp_i(x)

x=resnet_model(x,training=False)

x=Dropout(0.2)(x)

outputs=prediction_layer(x)

model=Model(inputs,outputs)

model.compile(optimizer=Adam(),loss=CategoricalCrossentropy(),metrics=['accuracy'])

model_history = model.fit(x=X_train,y=y_train,validation_data=(X_val,y_val),epochs=10)

acc = model_history.history['accuracy']

val_acc=model_history.history['val_accuracy']

loss= model_history.history['loss']

val_loss=model_history.history['val_loss']

epochs_range=range(10)

plt.figure(figsize=(15,8))

plt.subplot(1,2,1)

plt.plot(epochs_range,acc,label='training accuracy')

plt.plot(epochs_range,val_acc,label='Validation accuracy')

plt.legend(loc='lower right')

plt.title("Training and Validation Accuracy")



plt.figure(figsize=(15,8))

plt.subplot(1,2,2)

plt.plot(epochs_range,loss,label='training loss')

plt.plot(epochs_range,val_loss,label='Validation loss')

plt.legend(loc='upper right')

plt.title("Training and Validation loss")

model.evaluate(x_test,y_test)

y_pred=model.predict(x_test)

y_pred