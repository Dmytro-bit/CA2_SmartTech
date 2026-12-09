import ntpath
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils import shuffle

from model import nvidia_model, train_and_test_model
from training_plots import save_plot
from utils import display_augmented_and_original
from sklearn.model_selection import train_test_split

DATADIR = Path(__file__).resolve().parent.parent / "data"
num_bins = 25
samples_per_bin = 1000


def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail


def bin_and_plot_data(data):
    hist, bins = np.histogram(data['steering'], num_bins)
    print(bins)
    centre = (bins[:-1] + bins[1:]) * 0.5
    fig, ax = plt.subplots()
    ax.bar(centre, hist, width=0.05)
    ax.set(title="Recorded steering", xlabel="Steering", ylabel="Frames")
    save_plot(fig, "steering_distribution.png")
    return bins, centre


def load_data():
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data = pd.read_csv(os.path.join(DATADIR, 'driving_log.csv'), names=columns)
    pd.set_option('display.width', None)
    data['center'] = data['center'].apply(path_leaf)
    data['left'] = data['left'].apply(path_leaf)
    data['right'] = data['right'].apply(path_leaf)
    return data


def load_steering_img(datadir, data):
    image_path = []
    steerings = []
    correction = 0.2
    for i in range(len(data)):
        indexed_data = data.iloc[i]
        center, left, right = indexed_data['center'], indexed_data['left'], indexed_data['right']
        steering = float(indexed_data['steering'])

        image_path.append(os.path.join(datadir, center.strip()))
        steerings.append(steering)
        image_path.append(os.path.join(datadir, left.strip()))
        steerings.append(steering + correction)
        image_path.append(os.path.join(datadir, right.strip()))
        steerings.append(steering - correction)
    image_paths = np.asarray(image_path)
    steerings = np.asarray(steerings)
    return image_paths, steerings


def split_data(data):
    image_paths, steerings = load_steering_img(DATADIR / 'IMG', data)
    X_train, X_valid, y_train, y_valid = train_test_split(image_paths, steerings, test_size=0.2, random_state=77)
    print(f"Training samples {len(X_train)}, Validation samples {len(X_valid)}")
    return X_train, X_valid, y_train, y_valid, image_paths


def main():
    data = load_data()
    bins, centre = bin_and_plot_data(data)
    balanced_data = balance_data(data, bins)
    plot_balanced_data(balanced_data, centre)
    X_train, X_valid, y_train, y_valid, image_paths = split_data(balanced_data)
    strategy = tf.distribute.get_strategy()
    if len(tf.config.get_visible_devices("GPU")) > 1:
        strategy = tf.distribute.MirroredStrategy()
    print(f"Training replicas: {strategy.num_replicas_in_sync}", flush=True)
    with strategy.scope():
        model = nvidia_model()
    train_and_test_model(model, X_train, y_train, X_valid, y_valid)
    display_augmented_and_original(X_train, y_train)


def plot_balanced_data(balanced_data, centre):
    fig, ax = plt.subplots()
    hist, _ = np.histogram(balanced_data["steering"], num_bins)
    ax.bar(centre, hist, width=0.05)
    ax.axhline(samples_per_bin, color="tab:orange", label="Bin cap")
    ax.set(title="Steering after balancing", xlabel="Steering", ylabel="Frames")
    ax.legend()
    save_plot(fig, "balanced_steering_distribution.png")


def balance_data(data, bins):
    # Too many zeros, this would bias the model to pretty much always drive straight. This would be dangerous
    remove_list = []
    for i in range(num_bins):
        list_ = []
        for j in range(len(data['steering'])):
            if bins[i] <= data['steering'][j] <= bins[i + 1]:
                list_.append(j)
        list_ = shuffle(list_)
        list_ = list_[samples_per_bin:]
        remove_list.extend(list_)
    print("Remove: ", len(remove_list))
    data = data.drop(data.index[remove_list])
    print("Remaining: ", len(data))
    return data


if __name__ == "__main__":
    main()
