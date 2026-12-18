from pathlib import Path
import time
import numpy as np
import pandas as pd
import psutil
import onnxruntime as ort

RUTA_MODELOS = Path("modelos")
RUTA_RESULTADOS = Path("resultados")

MODELOS = [
    "unet_resnet34",
    "unet_mobilenetv2"
]

REPETICIONES = 30
CALENTAMIENTO = 5


def medir_modelo(nombre):
    print("\n" + "=" * 60)
    print(f"RENDIMIENTO: {nombre}")
    print("=" * 60)

    ruta = RUTA_MODELOS / f"{nombre}.onnx"

    proceso = psutil.Process()

    memoria_antes = proceso.memory_info().rss / (1024 * 1024)

    sesion = ort.InferenceSession(
        str(ruta),
        providers=["CPUExecutionProvider"]
    )

    entrada_nombre = sesion.get_inputs()[0].name
    salida_nombre = sesion.get_outputs()[0].name

    entrada = np.random.rand(
        1, 3, 256, 256
    ).astype(np.float32)

    # Calentamiento
    for _ in range(CALENTAMIENTO):
        sesion.run(
            [salida_nombre],
            {entrada_nombre: entrada}
        )

    tiempos = []

    for _ in range(REPETICIONES):
        inicio = time.perf_counter()

        sesion.run(
            [salida_nombre],
            {entrada_nombre: entrada}
        )

        fin = time.perf_counter()
        tiempos.append((fin - inicio) * 1000)

    memoria_despues = proceso.memory_info().rss / (1024 * 1024)

    latencia_media = np.mean(tiempos)
    latencia_minima = np.min(tiempos)
    latencia_maxima = np.max(tiempos)
    desviacion = np.std(tiempos)

    memoria_incremental = memoria_despues - memoria_antes

    tamano = ruta.stat().st_size / (1024 * 1024)

    print(f"Latencia media: {latencia_media:.2f} ms")
    print(f"Latencia mínima: {latencia_minima:.2f} ms")
    print(f"Latencia máxima: {latencia_maxima:.2f} ms")
    print(f"Desviación estándar: {desviacion:.2f} ms")
    print(f"Memoria antes: {memoria_antes:.2f} MB")
    print(f"Memoria después: {memoria_despues:.2f} MB")
    print(f"Incremento de memoria: {memoria_incremental:.2f} MB")
    print(f"Tamaño del modelo: {tamano:.2f} MB")

    return {
        "modelo": nombre,
        "latencia_media_ms": latencia_media,
        "latencia_minima_ms": latencia_minima,
        "latencia_maxima_ms": latencia_maxima,
        "desviacion_ms": desviacion,
        "memoria_incremental_mb": memoria_incremental,
        "memoria_total_mb": memoria_despues,
        "tamano_modelo_mb": tamano
    }


def main():
    print("=" * 60)
    print("COMPARACIÓN DE RENDIMIENTO ONNX")
    print("=" * 60)

    resultados = []

    for nombre in MODELOS:
        resultados.append(medir_modelo(nombre))

    df = pd.DataFrame(resultados)

    RUTA_RESULTADOS.mkdir(exist_ok=True)

    df.to_csv(
        RUTA_RESULTADOS / "rendimiento_onnx.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("RESUMEN COMPARATIVO")
    print("=" * 60)

    print(df.round(2).to_string(index=False))

    print("\nArchivo generado: resultados/rendimiento_onnx.csv")


if __name__ == "__main__":
    main()