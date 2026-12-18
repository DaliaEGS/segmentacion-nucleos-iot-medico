
from datasets import load_dataset
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

SEED = 42
IMAGE_SIZE = (256, 256)


def unir_mascaras(instancias):
    mascara_final = None

    for instancia in instancias:
        mascara = np.asarray(instancia.convert("L")) > 0

        if mascara_final is None:
            mascara_final = np.zeros(mascara.shape, dtype=bool)

        mascara_final |= mascara

    return mascara_final.astype(np.uint8) * 255


def procesar_imagen(muestra, identificador, split):
    imagen = muestra["image"].convert("RGB")
    mascara = unir_mascaras(muestra["instances"])

    imagen = imagen.resize(
        IMAGE_SIZE, Image.Resampling.BILINEAR
    )

    mascara = Image.fromarray(mascara).resize(
        IMAGE_SIZE, Image.Resampling.NEAREST
    )

    carpeta_imagen = Path(f"data/processed/images/{split}")
    carpeta_mascara = Path(f"data/processed/masks/{split}")

    carpeta_imagen.mkdir(parents=True, exist_ok=True)
    carpeta_mascara.mkdir(parents=True, exist_ok=True)

    ruta_imagen = carpeta_imagen / f"{identificador}.png"
    ruta_mascara = carpeta_mascara / f"{identificador}.png"

    imagen.save(ruta_imagen)
    mascara.save(ruta_mascara)

    conteo_real = len(muestra["instances"])

    registro = {
        "patient": identificador,
        "split": split,
        "tissue": muestra["tissue"],
        "nuclei_count": conteo_real,
        "image_path": str(ruta_imagen),
        "mask_path": str(ruta_mascara),
        "width": IMAGE_SIZE[0],
        "height": IMAGE_SIZE[1]
    }

    imagen.close()
    mascara.close()

    return registro


def main():
    print("=" * 60)
    print("PREPARACIÓN DEL DATASET MoNuSeg")
    print("=" * 60)

    print("\nCargando dataset...")
    dataset = load_dataset("RationAI/MoNuSeg")

    # Solo conservamos los identificadores, no las imágenes.
    referencias = []

    for nombre_split in dataset:
        for indice in range(len(dataset[nombre_split])):
            referencias.append((nombre_split, indice))

    rng = np.random.default_rng(SEED)
    rng.shuffle(referencias)

    total = len(referencias)
    n_train = round(total * 0.70)
    n_val = round(total * 0.15)

    particiones = {
        "train": referencias[:n_train],
        "val": referencias[n_train:n_train + n_val],
        "test": referencias[n_train + n_val:]
    }

    registros = []

    for split, elementos in particiones.items():
        print(f"\nProcesando: {split.upper()}")
        print("Imágenes:", len(elementos))

        for numero, (nombre_split, indice) in enumerate(elementos, 1):

            # Se recupera una sola muestra a la vez.
            muestra = dataset[nombre_split][indice]

            identificador = muestra["patient"]

            registro = procesar_imagen(
                muestra, identificador, split
            )

            registros.append(registro)

            print(
                f"[{numero}/{len(elementos)}] "
                f"{identificador} | "
                f"Núcleos: {registro['nuclei_count']}"
            )

            del muestra

    df = pd.DataFrame(registros)

    ruta_csv = Path("data/processed/manifest.csv")
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_csv, index=False)

    print("\n" + "=" * 60)
    print("RESUMEN DEL PROCESAMIENTO")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        subconjunto = df[df["split"] == split]

        print(f"\n{split.upper()}")
        print("Imágenes:", len(subconjunto))
        print("Núcleos reales:", subconjunto["nuclei_count"].sum())

    print("\nTotal de imágenes:", len(df))
    print("Total de núcleos:", df["nuclei_count"].sum())
    print("Manifiesto:", ruta_csv)
    print("\nPreparación completada.")


if __name__ == "__main__":
    main()
