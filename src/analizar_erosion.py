
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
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

KERNELS = [1, 3, 5, 7]
AREA_MINIMA = 5


def cargar_modelo(nombre, encoder):

    modelo = smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )

    pesos = torch.load(
        RUTA_MODELOS / f"{nombre}.pth",
        map_location=DISPOSITIVO,
        weights_only=True
    )

    modelo.load_state_dict(pesos)
    modelo.to(DISPOSITIVO)
    modelo.eval()

    return modelo


def predecir_mascara(modelo, ruta):

    imagen = cv2.imread(str(ruta))
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    entrada = imagen.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        entrada.transpose(2, 0, 1)
    ).unsqueeze(0).to(DISPOSITIVO)

    with torch.no_grad():
        salida = modelo(tensor)
        probabilidad = torch.sigmoid(salida)

    mascara = (
        probabilidad.squeeze().cpu().numpy() >= 0.5
    ).astype(np.uint8)

    return mascara


def contar_componentes(mascara):

    cantidad, etiquetas, estadisticas, centroides = (
        cv2.connectedComponentsWithStats(
            mascara.astype(np.uint8),
            connectivity=8
        )
    )

    conteo = 0

    for indice in range(1, cantidad):

        area = estadisticas[indice, cv2.CC_STAT_AREA]

        if area >= AREA_MINIMA:
            conteo += 1

    return conteo


def aplicar_erosion(mascara, tamano):

    if tamano == 1:
        return mascara.copy()

    kernel = np.ones(
        (tamano, tamano),
        dtype=np.uint8
    )

    erosionada = cv2.erode(
        mascara,
        kernel,
        iterations=1
    )

    return erosionada


def main():

    print("=" * 65)
    print("ANÁLISIS DE EROSIÓN MORFOLÓGICA")
    print("=" * 65)

    manifiesto = pd.read_csv(
        RUTA_DATOS / "manifest.csv"
    )

    datos_test = manifiesto[
        manifiesto["split"] == "test"
    ].copy()

    registros = []

    for nombre, encoder in MODELOS.items():

        print("\nMODELO:", nombre)

        modelo = cargar_modelo(nombre, encoder)

        for _, fila in datos_test.iterrows():

            ruta_imagen = Path(fila["image_path"])
            conteo_real = int(fila["nuclei_count"])

            mascara_original = predecir_mascara(
                modelo,
                ruta_imagen
            )

            for kernel in KERNELS:

                mascara_procesada = aplicar_erosion(
                    mascara_original,
                    kernel
                )

                conteo = contar_componentes(
                    mascara_procesada
                )

                error = abs(conteo_real - conteo)

                error_pct = (
                    error / conteo_real * 100
                    if conteo_real > 0 else 0
                )

                registros.append({
                    "modelo": nombre,
                    "imagen": ruta_imagen.name,
                    "kernel": kernel,
                    "conteo_real": conteo_real,
                    "conteo_predicho": conteo,
                    "error_absoluto": error,
                    "error_porcentual": error_pct
                })

                print(
                    f"Kernel {kernel}x{kernel} | "
                    f"Real: {conteo_real} | "
                    f"Predicho: {conteo} | "
                    f"Error: {error_pct:.2f}%"
                )

        del modelo

    df = pd.DataFrame(registros)

    RUTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_csv = (
        RUTA_RESULTADOS / "analisis_erosion.csv"
    )

    df.to_csv(ruta_csv, index=False)

    resumen = df.groupby(
        ["modelo", "kernel"]
    ).agg(
        error_absoluto_medio=("error_absoluto", "mean"),
        error_porcentual_medio=("error_porcentual", "mean"),
        conteo_medio=("conteo_predicho", "mean")
    ).reset_index()

    print("\n" + "=" * 65)
    print("RESUMEN DE EROSIÓN")
    print("=" * 65)

    print(resumen.round(2).to_string(index=False))

    print("\nArchivo generado:", ruta_csv)
    print("Análisis completado.")


if __name__ == "__main__":
    main()
