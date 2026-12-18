from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

RUTA_MODELOS = Path("modelos")


def verificar_modelo(nombre):
    print("\n" + "=" * 60)
    print(f"VERIFICANDO: {nombre}")
    print("=" * 60)

    ruta = RUTA_MODELOS / f"{nombre}.onnx"

    # Verificar estructura ONNX
    modelo = onnx.load(str(ruta))
    onnx.checker.check_model(modelo)
    print("Estructura ONNX: válida")

    # Crear sesión de inferencia
    sesion = ort.InferenceSession(
        str(ruta),
        providers=["CPUExecutionProvider"]
    )

    entrada_nombre = sesion.get_inputs()[0].name
    salida_nombre = sesion.get_outputs()[0].name

    # Imagen simulada de 256 x 256 RGB
    entrada = np.random.rand(
        1, 3, 256, 256
    ).astype(np.float32)

    salida = sesion.run(
        [salida_nombre],
        {entrada_nombre: entrada}
    )[0]

    print(f"Entrada: {entrada.shape}")
    print(f"Salida: {salida.shape}")
    print(f"Valores mínimos: {salida.min():.4f}")
    print(f"Valores máximos: {salida.max():.4f}")
    print(f"Tamaño ONNX: {ruta.stat().st_size / (1024*1024):.2f} MB")
    print("Inferencia: correcta")


def main():
    print("=" * 60)
    print("VERIFICACIÓN DE MODELOS ONNX")
    print("=" * 60)

    verificar_modelo("unet_resnet34")
    verificar_modelo("unet_mobilenetv2")

    print("\nVerificación finalizada.")


if __name__ == "__main__":
    main()