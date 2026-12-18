from pathlib import Path
import torch
import segmentation_models_pytorch as smp

RUTA_MODELOS = Path("modelos")
DISPOSITIVO = torch.device("cpu")

MODELOS = {
    "unet_resnet34": "resnet34",
    "unet_mobilenetv2": "mobilenet_v2"
}


def exportar_modelo(nombre, encoder):
    print("\n" + "=" * 60)
    print(f"EXPORTANDO: {nombre}")
    print("=" * 60)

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
    modelo.eval()

    entrada = torch.randn(1, 3, 256, 256)

    ruta_salida = RUTA_MODELOS / f"{nombre}.onnx"

    torch.onnx.export(
        modelo,
        entrada,
        str(ruta_salida),
        input_names=["imagen"],
        output_names=["mascara"],
        dynamic_axes={
            "imagen": {0: "batch"},
            "mascara": {0: "batch"}
        },
        opset_version=12,
        dynamo=False
    )

    tamano = ruta_salida.stat().st_size / (1024 * 1024)

    print(f"Archivo: {ruta_salida}")
    print(f"Tamaño: {tamano:.2f} MB")
    print("Exportación completada.")


def main():
    print("=" * 60)
    print("EXPORTACIÓN DE MODELOS A ONNX")
    print("=" * 60)

    for nombre, encoder in MODELOS.items():
        exportar_modelo(nombre, encoder)

    print("\nTodos los modelos fueron exportados.")


if __name__ == "__main__":
    main()