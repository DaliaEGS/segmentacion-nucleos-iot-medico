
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

UMBRAL = 0.5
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


def contar_componentes(mascara):

    cantidad, etiquetas, estadisticas, centroides = (
        cv2.connectedComponentsWithStats(
            mascara.astype(np.uint8),
            connectivity=8
        )
    )

    conteo = 0

    for indice in range(1, cantidad):

        area = estadisticas[
            indice, cv2.CC_STAT_AREA
        ]

        if area >= AREA_MINIMA:
            conteo += 1

    return conteo


def predecir_mascara(modelo, ruta_imagen):

    imagen = cv2.imread(str(ruta_imagen))

    imagen = cv2.cvtColor(
        imagen,
        cv2.COLOR_BGR2RGB
    )

    entrada = imagen.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        entrada.transpose(2, 0, 1)
    ).unsqueeze(0).to(DISPOSITIVO)

    with torch.no_grad():
        salida = modelo(tensor)
        probabilidades = torch.sigmoid(salida)

    mascara = (
        probabilidades.squeeze().cpu().numpy() >= UMBRAL
    ).astype(np.uint8)

    return mascara


def calcular_error(conteo_real, conteo_predicho):

    error_absoluto = abs(
        conteo_real - conteo_predicho
    )

    error_porcentual = (
        error_absoluto / conteo_real * 100
        if conteo_real > 0 else 0
    )

    return error_absoluto, error_porcentual


def main():

    print("=" * 65)
    print("CONTEO DE NÚCLEOS CON CONNECTED COMPONENTS")
    print("=" * 65)

    manifiesto = pd.read_csv(
        RUTA_DATOS / "manifest.csv"
    )

    datos_test = manifiesto[
        manifiesto["split"] == "test"
    ].copy()

    registros = []

    for nombre, encoder in MODELOS.items():

        print("\n" + "=" * 65)
        print("MODELO:", nombre)
        print("=" * 65)

        modelo = cargar_modelo(nombre, encoder)

        errores = []
        errores_porcentuales = []

        for _, fila in datos_test.iterrows():

            ruta_imagen = Path(fila["image_path"])

            mascara = predecir_mascara(
                modelo,
                ruta_imagen
            )

            conteo_predicho = contar_componentes(
                mascara
            )

            conteo_real = int(
                fila["nuclei_count"]
            )

            error_abs, error_pct = calcular_error(
                conteo_real,
                conteo_predicho
            )

            errores.append(error_abs)
            errores_porcentuales.append(error_pct)

            registros.append({
                "modelo": nombre,
                "imagen": ruta_imagen.name,
                "conteo_real": conteo_real,
                "conteo_predicho": conteo_predicho,
                "error_absoluto": error_abs,
                "error_porcentual": error_pct
            })

            print(
                f"{ruta_imagen.name}\n"
                f"  Real: {conteo_real} | "
                f"Predicho: {conteo_predicho} | "
                f"Error: {error_abs} | "
                f"Error: {error_pct:.2f}%"
            )

        print("\nRESUMEN DEL MODELO")
        print(
            "Error absoluto medio:",
            f"{np.mean(errores):.2f}"
        )
        print(
            "Error porcentual medio:",
            f"{np.mean(errores_porcentuales):.2f}%"
        )

        del modelo

    df = pd.DataFrame(registros)

    RUTA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_csv = (
        RUTA_RESULTADOS / "conteo_nucleos.csv"
    )

    df.to_csv(ruta_csv, index=False)

    print("\n" + "=" * 65)
    print("RESUMEN COMPARATIVO")
    print("=" * 65)

    resumen = df.groupby("modelo").agg(
        error_absoluto_medio=("error_absoluto", "mean"),
        error_porcentual_medio=("error_porcentual", "mean")
    )

    print(resumen.round(2))

    print("\nResultados guardados en:", ruta_csv)
    print("Conteo completado.")


if __name__ == "__main__":
    main()

