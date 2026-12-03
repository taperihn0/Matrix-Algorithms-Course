import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def calculate_eigenvalues(channel):
    A = channel.astype(np.float64)

    # Tworzymy mniejszą macierz Grama
    if A.shape[0] <= A.shape[1]:
        gram = A @ A.T
    else:
        gram = A.T @ A

    # Obliczamy wartości własne macierzy symetrycznej
    eigenvalues = np.linalg.eigvalsh(gram)
    eigenvalues = eigenvalues[::-1]
    ids = [i for i in range(0, len(eigenvalues))]

    
    plt.scatter(ids, eigenvalues)
    plt.yscale("log")
    plt.xlabel("Indeks")
    plt.ylabel("Wartość własna (log)")
    plt.title("Widmo wartości własnych")
    plt.grid()
    plt.show()

    # Sortujemy malejąco
    eigenvalues = np.sort(eigenvalues)[::-1]

    n = len(eigenvalues)

    return {
        "first": eigenvalues[0],
        "middle": eigenvalues[n // 2],
        "last": eigenvalues[-1]
    }


def main():
    image_path = input("Podaj ścieżkę do obrazu BMP: ")

    # Wczytanie obrazu i konwersja do RGB
    image = Image.open(image_path).convert("RGB")

    # Konwersja do macierzy NumPy
    image_array = np.array(image)

    # Rozdzielenie kanałów
    channels = {
        "R": image_array[:, :, 0],
        "G": image_array[:, :, 1],
        "B": image_array[:, :, 2]
    }

    for name, channel in channels.items():
        values = calculate_eigenvalues(channel)

        print(f"\nKanał {name}:")
        print(f"Pierwsza wartość własna:  {values['first']:.4f}")
        print(f"Środkowa wartość własna:  {values['middle']:.4f}")
        print(f"Ostatnia wartość własna:  {values['last']:.4f}")


if __name__ == "__main__":
    main()
