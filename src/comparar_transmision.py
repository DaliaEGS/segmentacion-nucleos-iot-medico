from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
import onnxruntime as ort

RUTA_DATOS = Path("data/processed")
RUTA_MODELO = Path("modelos/unet_mobilenetv2.onnx")
RUTA_RESULTADOS = Path("resultados")

AREA_MINIMA = 5
KERNEL_EROSION = 3
CALIDAD_JPEG = 85


def cargar_sesion():
    return ort.InferenceSession(
        str(RUTA_MODELO),
        providers=["CPUExecutionProvider"]
    )


def obtener_mediciones(sesion, ruta_imagen):
    imagen = cv2.imread(str(ruta_imagen))

    rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

    entrada = rgb.astype(np.float32) / 255.0
    entrada = entrada.transpose(2, 0, 1)
    entrada = np.expand_dims(entrada, axis=0)

    entrada_nombre = sesion.get_inputs()[0].name
    salida_nombre = sesion.get_outputs()[0].name

    salida = sesion.run(
        [salida_nombre],
        {entrada_nombre: entrada.astype(np.float32)}
    )[0]

    logits = salida[0, 0]
    mascara = (logits >= 0).astype(np.uint8)

    kernel = np.ones(
        (KERNEL_EROSION, KERNEL_EROSION),
        dtype=np.uint8
    )

    mascara = cv2.erode(
        mascara,
        kernel,
        iterations=1
    )

    cantidad, etiquetas, estadisticas, centroides = (
        cv2.connectedComponentsWithStats(
            mascara,
            connectivity=8
        )
    )

    areas = []

    for indice in range(1, cantidad):
        area = int(estadisticas[indice, cv2.CC_STAT_AREA])

        if area >= AREA_MINIMA:
            areas.append(area)

    return rgb, areas


def medir_tamanos(rgb, areas, nombre_imagen):
    # Imagen RGB sin comprimir
    tamano_raw = rgb.nbytes

    # Imagen PNG
    exito_png, png = cv2.imencode(
        ".png",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    )

    # Imagen JPEG
    exito_jpeg, jpeg = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG]
    )

    if not exito_png or not exito_jpeg:
        raise RuntimeError("No fue posible codificar la imagen.")

    # Mensaje compacto con mediciones
    mensaje = {
        "imagen": nombre_imagen,
        "numero_nucleos": len(areas),
        "areas_px": areas
    }

    mensaje_json = json.dumps(
        mensaje,
        separators=(",", ":")
    ).encode("utf-8")

    tamano_json = len(mensaje_json)

    return {
        "imagen": nombre_imagen,
        "nucleos_detectados": len(areas),
        "imagen_raw_bytes": tamano_raw,
        "imagen_png_bytes": len(png),
        "imagen_jpeg_bytes": len(jpeg),
        "mensaje_mediciones_bytes": tamano_json,
        "reduccion_vs_png_pct": (
            (1 - tamano_json / len(png)) * 100
        ),
        "reduccion_vs_jpeg_pct": (
            (1 - tamano_json / len(jpeg)) * 100
        )
    }


def main():
    print("=" * 65)
    print("COMPARACIÓN DE TAMAÑOS DE TRANSMISIÓN")
    print("=" * 65)

    manifiesto = pd.read_csv(
        RUTA_DATOS / "manifest.csv"
    )

    datos_test = manifiesto[
        manifiesto["split"] == "test"
    ].copy()

    sesion = cargar_sesion()
    resultados = []

    for _, fila in datos_test.iterrows():
        ruta = Path(fila["image_path"])

        rgb, areas = obtener_mediciones(
            sesion,
            ruta
        )

        resultado = medir_tamanos(
            rgb,
            areas,
            ruta.name
        )

        resultados.append(resultado)

        print(f"\nImagen: {ruta.name}")
        print(f"Núcleos detectados: {len(areas)}")
        print(
            f"Imagen RAW: "
            f"{resultado['imagen_raw_bytes']} bytes"
        )
        print(
            f"Imagen PNG: "
            f"{resultado['imagen_png_bytes']} bytes"
        )
        print(
            f"Imagen JPEG: "
            f"{resultado['imagen_jpeg_bytes']} bytes"
        )
        print(
            f"Mensaje de mediciones: "
            f"{resultado['mensaje_mediciones_bytes']} bytes"
        )

    df = pd.DataFrame(resultados)

    RUTA_RESULTADOS.mkdir(exist_ok=True)

    df.to_csv(
        RUTA_RESULTADOS / "comparacion_transmision.csv",
        index=False
    )

    columnas = [
        "imagen_raw_bytes",
        "imagen_png_bytes",
        "imagen_jpeg_bytes",
        "mensaje_mediciones_bytes"
    ]

    print("\n" + "=" * 65)
    print("PROMEDIO DE TAMAÑOS")
    print("=" * 65)

    print(df[columnas].mean().round(2).to_string())

    print("\nREDUCCIÓN PROMEDIO")
    print(
        f"Respecto a PNG: "
        f"{df['reduccion_vs_png_pct'].mean():.2f}%"
    )
    print(
        f"Respecto a JPEG: "
        f"{df['reduccion_vs_jpeg_pct'].mean():.2f}%"
    )

    print(
        "\nArchivo generado: "
        "resultados/comparacion_transmision.csv"
    )


if __name__ == "__main__":
    main()