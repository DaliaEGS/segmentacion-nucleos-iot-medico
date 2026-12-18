
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import numpy as np
import random


RUTA_BASE = Path("data/processed")
RUTA_IMAGENES = RUTA_BASE / "images" / "train"
RUTA_MASCARAS = RUTA_BASE / "masks" / "train"


def main():

    print("=" * 60)
    print("INSPECCIÓN VISUAL DEL DATASET MoNuSeg")
    print("=" * 60)

    archivos = sorted(RUTA_IMAGENES.glob("*.png"))

    if not archivos:
        print("ERROR: No se encontraron imágenes.")
        return

    random.seed(42)

    seleccion = random.sample(
        archivos,
        min(4, len(archivos))
    )

    fig, axes = plt.subplots(
        len(seleccion),
        3,
        figsize=(15, 5 * len(seleccion))
    )

    if len(seleccion) == 1:
        axes = np.array([axes])

    for fila, ruta_imagen in enumerate(seleccion):

        ruta_mascara = RUTA_MASCARAS / ruta_imagen.name

        # Cargar imagen original
        imagen = cv2.imread(str(ruta_imagen))

        if imagen is None:
            print(f"No se pudo cargar: {ruta_imagen}")
            continue

        imagen = cv2.cvtColor(
            imagen,
            cv2.COLOR_BGR2RGB
        )

        # Cargar máscara binaria
        mascara = cv2.imread(
            str(ruta_mascara),
            cv2.IMREAD_GRAYSCALE
        )

        if mascara is None:
            print(f"No se pudo cargar: {ruta_mascara}")
            continue

        # Crear superposición roja
        superpuesta = imagen.copy()

        zona = mascara > 0

        color_rojo = np.array(
            [255, 0, 0],
            dtype=np.float32
        )

        superpuesta[zona] = (
            0.5 * superpuesta[zona].astype(np.float32)
            + 0.5 * color_rojo
        ).astype(np.uint8)

        # Mostrar imagen original
        axes[fila][0].imshow(imagen)
        axes[fila][0].set_title("Imagen original")

        # Mostrar máscara binaria
        axes[fila][1].imshow(
            mascara,
            cmap="gray",
            vmin=0,
            vmax=255
        )
        axes[fila][1].set_title("Máscara binaria")

        # Mostrar superposición
        axes[fila][2].imshow(superpuesta)
        axes[fila][2].set_title("Máscara superpuesta")

        # Quitar ejes
        for columna in range(3):
            axes[fila][columna].axis("off")

        print(
            f"{ruta_imagen.name} | "
            f"Dimensiones: {imagen.shape} | "
            f"Píxeles de máscara: {int(zona.sum())}"
        )

    plt.tight_layout()

    # Guardar resultado
    carpeta_resultados = Path("resultados/imagenes")
    carpeta_resultados.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_salida = (
        carpeta_resultados / "inspeccion_dataset.png"
    )

    plt.savefig(
        ruta_salida,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nVisualización guardada en:", ruta_salida)
    print("Inspección completada.")

    plt.show()


if __name__ == "__main__":
    main()
