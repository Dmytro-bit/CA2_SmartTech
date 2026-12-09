import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from data_processing import batch_generator


def nvidia_model():
    model = Sequential()
    model.add(Conv2D(24, (5, 5), strides=(2, 2), input_shape=(66, 200, 3), activation="elu"))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation="elu"))
    model.add(Conv2D(64, (3, 3), activation="elu"))
    model.add(Conv2D(64, (3, 3), activation="elu"))
    # model.add(Dropout(0.5))
    model.add(Flatten())
    model.add(Dense(100, activation="elu"))
    # model.add(Dropout(0.5))
    model.add(Dense(50, activation="elu"))
    # model.add(Dropout(0.5))
    model.add(Dense(10, activation="elu"))
    # model.add(Dropout(0.5))
    model.add(Dense(1))
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss='mse', optimizer=optimizer)
    return model


def train_and_test_model(model, X_train, y_train, X_valid, y_valid):
    print(model.summary)
    history = model.fit(batch_generator(X_train, y_train, 100, 1), steps_per_epoch=100, epochs=20,
                        validation_data=batch_generator(X_valid, y_valid, 100, 0), validation_steps=100, verbose=1,
                        shuffle=1)
    model.save('basic_augmented_nvidia_model.keras')
    # This is a regression problem so accuracy is not an appropriate metric
    # You would have to get the steering angle exactly right for it to be
    # counted as accurate. As there are an infinite number of steering angles
    # this is almost impossible. Plot the loss instead
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['training', 'validation'])
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.show()
