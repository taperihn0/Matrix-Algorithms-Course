import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv

def calculate_eigenvalues(channel):
    A = channel.astype(np.float64)

    if A.shape[0] <= A.shape[1]:
        gram = A @ A.T
    else:
        gram = A.T @ A

    eigenvalues = np.linalg.eigvalsh(gram)
    eigenvalues = eigenvalues[::-1]
    ids = [i for i in range(0, len(eigenvalues))]

    '''
    plt.scatter(ids, eigenvalues)
    plt.yscale("log")
    plt.xlabel("Indeks")
    plt.ylabel("Wartość własna (log)")
    plt.title("Widmo wartości własnych")
    plt.grid()
    plt.show()
    '''
    

    eigenvalues = np.sort(eigenvalues)[::-1]
    eigenvalues = np.sqrt(eigenvalues)

    n = len(eigenvalues)

    return {
        "first": eigenvalues[0],
        "middle": eigenvalues[n // 2],
        "last": eigenvalues[-1]
    }


def main():
    image_path = '/Users/kajetanserwecinski/Documents/Programming/Matrix-Algorithms-Course/lab3/pictures/raw/obrazek.bmp'

    image = np.array(
    Image.open(image_path).convert("RGB"),
    dtype=np.float32
)
    # Normalizacja RGB do [0, 1]
    image /= 255.0

    # Konwersja RGB -> HSV
    hsv = rgb_to_hsv(image)

    # Wyodrębnienie kanałów
    channels = {
        "H": hsv[:, :, 0] * 360.0,
        "S": hsv[:, :, 1],
        "V": hsv[:, :, 2]
    }

    for name, channel in channels.items():
        values = calculate_eigenvalues(channel)

        print(f"\nKanał {name}:")
        print(f"Pierwsza wartość własna:  {values['first']:.4f}")
        print(f"Środkowa wartość własna:  {values['middle']:.4f}")
        print(f"Ostatnia wartość własna:  {values['last']:.4f}")


if __name__ == "__main__":
    main()
