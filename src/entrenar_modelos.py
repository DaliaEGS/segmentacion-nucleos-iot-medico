
from pathlib import Path
import time
import csv

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp


# ============================================================
# CONFIGURACIÓN
# ============================================================

RUTA_DATOS = Path("data/processed")
RUTA_MODELOS = Path("modelos")
RUTA_RESULTADOS = Path("resultados")

EPOCAS = 15
BATCH_SIZE = 4
LEARNING_RATE = 0.0001
NUM_WORKERS = 0

DISPOSITIVO = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# DATASET
# ============================================================

class NucleiDataset(Dataset):

    def __init__(self, split):

        self.ruta_imagenes = RUTA_DATOS / "images" / split
        self.ruta_mascaras = RUTA_DATOS / "masks" / split

        self.archivos = sorted(
            self.ruta_imagenes.glob("*.png")
        )

    def __len__(self):
        return len(self.archivos)

    def __getitem__(self, indice):

        ruta_imagen = self.archivos[indice]
        ruta_mascara = self.ruta_mascaras / ruta_imagen.name

        imagen = cv2.imread(str(ruta_imagen))
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

        mascara = cv2.imread(
            str(ruta_mascara),
            cv2.IMREAD_GRAYSCALE
        )

        imagen = imagen.astype(np.float32) / 255.0

        mascara = (mascara > 0).astype(np.float32)

        imagen = torch.from_numpy(
            imagen.transpose(2, 0, 1)
        )

        mascara = torch.from_numpy(
            mascara[None, :, :]
        )

        return imagen, mascara


# ============================================================
# MÉTRICAS
# ============================================================

def calcular_metricas(prediccion, mascara):

    prediccion = (prediccion > 0.5).float()

    interseccion = (prediccion * mascara).sum()

    union = (
        prediccion.sum()
        + mascara.sum()
        - interseccion
    )

    epsilon = 1e-7

    iou = (
        interseccion + epsilon
    ) / (
        union + epsilon
    )

    dice = (
        2 * interseccion + epsilon
    ) / (
        prediccion.sum()
        + mascara.sum()
        + epsilon
    )

    return iou.item(), dice.item()


# ============================================================
# ENTRENAMIENTO
# ============================================================

def entrenar_modelo(nombre, encoder):

    print("\n" + "=" * 65)
    print("ENTRENAMIENTO:", nombre)
    print("=" * 65)

    modelo = smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    modelo = modelo.to(DISPOSITIVO)

    parametros = sum(
        p.numel() for p in modelo.parameters()
    )

    print("Dispositivo:", DISPOSITIVO)
    print("Parámetros:", f"{parametros:,}")

    dataset_train = NucleiDataset("train")
    dataset_val = NucleiDataset("val")

    loader_train = DataLoader(
        dataset_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    loader_val = DataLoader(
        dataset_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    criterio_bce = nn.BCEWithLogitsLoss()

    criterio_dice = smp.losses.DiceLoss(
        mode="binary",
        from_logits=True
    )

    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=LEARNING_RATE
    )

    mejor_dice = 0.0
    historial = []

    inicio_total = time.perf_counter()

    for epoca in range(EPOCAS):

        # ----------------------------
        # ENTRENAMIENTO
        # ----------------------------

        modelo.train()

        perdida_train = 0.0

        for imagenes, mascaras in loader_train:

            imagenes = imagenes.to(DISPOSITIVO)
            mascaras = mascaras.to(DISPOSITIVO)

            optimizador.zero_grad()

            salidas = modelo(imagenes)

            perdida = (
                0.5 * criterio_bce(salidas, mascaras)
                + 0.5 * criterio_dice(salidas, mascaras)
            )

            perdida.backward()
            optimizador.step()

            perdida_train += perdida.item()

        perdida_train /= len(loader_train)

        # ----------------------------
        # VALIDACIÓN
        # ----------------------------

        modelo.eval()

        perdida_val = 0.0
        suma_iou = 0.0
        suma_dice = 0.0
        lotes = 0

        with torch.no_grad():

            for imagenes, mascaras in loader_val:

                imagenes = imagenes.to(DISPOSITIVO)
                mascaras = mascaras.to(DISPOSITIVO)

                salidas = modelo(imagenes)

                perdida = (
                    0.5 * criterio_bce(salidas, mascaras)
                    + 0.5 * criterio_dice(salidas, mascaras)
                )

                probabilidades = torch.sigmoid(salidas)

                iou, dice = calcular_metricas(
                    probabilidades,
                    mascaras
                )

                perdida_val += perdida.item()
                suma_iou += iou
                suma_dice += dice
                lotes += 1

        perdida_val /= lotes
        promedio_iou = suma_iou / lotes
        promedio_dice = suma_dice / lotes

        historial.append({
            "epoca": epoca + 1,
            "perdida_train": perdida_train,
            "perdida_val": perdida_val,
            "iou_val": promedio_iou,
            "dice_val": promedio_dice
        })

        print(
            f"Época {epoca + 1:02d}/{EPOCAS} | "
            f"Train Loss: {perdida_train:.4f} | "
            f"Val Loss: {perdida_val:.4f} | "
            f"IoU: {promedio_iou:.4f} | "
            f"Dice: {promedio_dice:.4f}"
        )

        # Guardar el mejor modelo
        if promedio_dice > mejor_dice:

            mejor_dice = promedio_dice

            RUTA_MODELOS.mkdir(
                parents=True,
                exist_ok=True
            )

            torch.save(
                modelo.state_dict(),
                RUTA_MODELOS / f"{nombre}.pth"
            )

    tiempo_total = time.perf_counter() - inicio_total

    # Guardar historial
    RUTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_historial = (
        RUTA_RESULTADOS / f"historial_{nombre}.csv"
    )

    with open(
        ruta_historial,
        "w",
        newline="",
        encoding="utf-8"
    ) as archivo:

        escritor = csv.DictWriter(
            archivo,
            fieldnames=historial[0].keys()
        )

        escritor.writeheader()
        escritor.writerows(historial)

    tamano_mb = (
        RUTA_MODELOS / f"{nombre}.pth"
    ).stat().st_size / (1024 ** 2)

    resultado = {
        "modelo": nombre,
        "encoder": encoder,
        "parametros": parametros,
        "mejor_dice": mejor_dice,
        "tamano_mb": tamano_mb,
        "tiempo_entrenamiento_seg": tiempo_total
    }

    print("\nRESUMEN:", nombre)
    print("Mejor Dice:", f"{mejor_dice:.4f}")
    print("Tamaño:", f"{tamano_mb:.2f} MB")
    print("Tiempo:", f"{tiempo_total:.2f} segundos")

    del modelo

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return resultado


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():

    print("=" * 65)
    print("SEGMENTACIÓN DE NÚCLEOS CELULARES")
    print("=" * 65)

    print("Dispositivo disponible:", DISPOSITIVO)
    print("Épocas:", EPOCAS)
    print("Batch size:", BATCH_SIZE)

    resultados = []

    configuraciones = [
        ("unet_resnet34", "resnet34"),
        ("unet_mobilenetv2", "mobilenet_v2")
    ]

    for nombre, encoder in configuraciones:

        resultado = entrenar_modelo(
            nombre,
            encoder
        )

        resultados.append(resultado)

    # Guardar comparación
    RUTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_comparacion = (
        RUTA_RESULTADOS / "comparacion_modelos.csv"
    )

    with open(
        ruta_comparacion,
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
    print("COMPARACIÓN FINAL")
    print("=" * 65)

    for resultado in resultados:

        print("\nModelo:", resultado["modelo"])
        print("Parámetros:", f'{resultado["parametros"]:,}')
        print("Dice:", f'{resultado["mejor_dice"]:.4f}')
        print("Tamaño:", f'{resultado["tamano_mb"]:.2f} MB')

    print("\nResultados guardados en:", ruta_comparacion)
    print("Entrenamiento completado.")


if __name__ == "__main__":
    main()
