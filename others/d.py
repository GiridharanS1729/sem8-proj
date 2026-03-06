import tensorflow as tf

model = tf.keras.applications.ResNet152(weights="imagenet")

model.save("resnet152_model.keras")