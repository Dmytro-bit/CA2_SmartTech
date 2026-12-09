import random

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from data_processing import random_augment


def display_augmented_and_original(image_paths, steering_angle):
    random_index = random.randint(0, 3000)
    image = image_paths[random_index]
    steering_angle = steering_angle[random_index]
    original_image = mpimg.imread(image)
    augmented_image, steering_angle = random_augment(image, steering_angle)
    fig, axs = plt.subplots(1, 2, figsize=(15, 10))
    fig.tight_layout()
    axs[0].imshow(original_image)
    axs[0].set_title("Original Image" + str(steering_angle))
    axs[1].imshow(augmented_image)
    axs[1].set_title("Augmented Image" + str(steering_angle))
    plt.show()
