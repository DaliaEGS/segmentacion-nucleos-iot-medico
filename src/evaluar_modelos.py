
from pathlib import Path
import csv

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp


RUTA_DATOS = Path("data/processed")
RUTA_MODELOS = Path("modelos")
RUTA_RESULTADOS = Path("resultados")

DISPOSITIVO = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODELOS = {
    "unet_resnet34": "resnet34",
    "unet_mobilenetv2": "mobilenet_v2"
}


def cargar_modelo(nombre, encoder):

    modelo = smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    ruta_pesos = RUTA_MODELOS / f"{nombre}.pth"

    estado = torch.load(
        ruta_pesos,
        map_location=DISPOSITIVO,
        weights_only=True
    )

    modelo.load_state_dict(estado)
    modelo.to(DISPOSITIVO)
    modelo.eval()

    return modelo


def evaluar_imagen(modelo, ruta_imagen, ruta_mascara):

    imagen = cv2.imread(str(ruta_imagen))
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    mascara_real = cv2.imread(
        str(ruta_mascara),
        cv2.IMREAD_GRAYSCALE
    )

    entrada = imagen.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        entrada.transpose(2, 0, 1)
    ).unsqueeze(0).to(DISPOSITIVO)

    with torch.no_grad():
        salida = modelo(tensor)
        probabilidad = torch.sigmoid(salida)

    prediccion = (
        probabilidad.squeeze().cpu().numpy() > 0.5
    ).astype(np.uint8)

    real = (mascara_real > 0).astype(np.uint8)

    interseccion = np.logical_and(
        prediccion, real
    ).sum()

    union = np.logical_or(
        prediccion, real
    ).sum()

    suma = prediccion.sum() + real.sum()

    iou = interseccion / (union + 1e-7)

    dice = (
        2 * interseccion
    ) / (suma + 1e-7)

    return imagen, real, prediccion, iou, dice


def guardar_visualizacion(
    nombre,
    imagen,
    real,
    prediccion,
    identificador
):

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(imagen)
    axes[0].set_title("Imagen original")

    axes[1].imshow(real, cmap="gray")
    axes[1].set_title("Máscara real")

    axes[2].imshow(prediccion, cmap="gray")
    axes[2].set_title("Predicción")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    carpeta = RUTA_RESULTADOS / "predicciones" / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        carpeta / f"{identificador}.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    print("=" * 65)
    print("EVALUACIÓN DE MODELOS - CONJUNTO TEST")
    print("=" * 65)

    ruta_imagenes = RUTA_DATOS / "images" / "test"
    ruta_mascaras = RUTA_DATOS / "masks" / "test"

    archivos = sorted(ruta_imagenes.glob("*.png"))

    resultados = []

    for nombre, encoder in MODELOS.items():

        print("\nModelo:", nombre)

        modelo = cargar_modelo(nombre, encoder)

        ious = []
        dices = []

        for indice, ruta_imagen in enumerate(archivos):

            ruta_mascara = ruta_mascaras / ruta_imagen.name

            imagen, real, prediccion, iou, dice = (
                evaluar_imagen(
                    modelo,
                    ruta_imagen,
                    ruta_mascara
                )
            )

            ious.append(iou)
            dices.append(dice)

            print(
                f"{ruta_imagen.stem} | "
                f"IoU: {iou:.4f} | Dice: {dice:.4f}"
            )

            # Guardar las primeras cuatro predicciones
            if indice < 4:
                guardar_visualizacion(
                    nombre,
                    imagen,
                    real,
                    prediccion,
                    ruta_imagen.stem
                )

        resultado = {
            "modelo": nombre,
            "iou_test": float(np.mean(ious)),
            "dice_test": float(np.mean(dices)),
            "imagenes_test": len(archivos)
        }

        resultados.append(resultado)

        print("\nPromedio IoU:", f"{resultado['iou_test']:.4f}")
        print("Promedio Dice:", f"{resultado['dice_test']:.4f}")

        del modelo

    RUTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    ruta_csv = RUTA_RESULTADOS / "evaluacion_test.csv"

    with open(
        ruta_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=resultados[0].keys()
        )

        escritor.writeheader()
        escritor.writerows(resultados)

    print("\n" + "=" * 65)
    print("COMPARACIÓN EN TEST")
    print("=" * 65)

    for resultado in resultados:
        print(
            resultado["modelo"],
            "| IoU:", f"{resultado['iou_test']:.4f}",
            "| Dice:", f"{resultado['dice_test']:.4f}"
        )

    print("\nResultados:", ruta_csv)
    print("Predicciones: resultados/predicciones/")
    print("\nEvaluación completada.")


if __name__ == "__main__":
    main()
