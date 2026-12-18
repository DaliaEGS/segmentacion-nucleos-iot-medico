
from datasets import load_dataset
import numpy as np

def main():

    dataset = load_dataset("RationAI/MoNuSeg")

    pacientes_train = set()
    pacientes_test = set()

    print("=" * 60)
    print("ANÁLISIS DE MoNuSeg")
    print("=" * 60)

    for split in dataset:

        print(f"\nPARTICIÓN: {split}")

        conteos = []
        pacientes = set()

        for muestra in dataset[split]:

            paciente = muestra["patient"]
            pacientes.add(paciente)

            numero_nucleos = len(muestra["instances"])
            conteos.append(numero_nucleos)

            print(
                f"{paciente} | "
                f"Núcleos: {numero_nucleos}"
            )

        print("\nRESUMEN:")
        print("Imágenes:", len(conteos))
        print("Núcleos totales:", sum(conteos))
        print("Promedio:", round(np.mean(conteos), 2))
        print("Mínimo:", min(conteos))
        print("Máximo:", max(conteos))
        print("Pacientes únicos:", len(pacientes))

        if split == "train":
            pacientes_train = pacientes
        else:
            pacientes_test = pacientes

    print("\nSOLAPAMIENTO DE PACIENTES:")
    print(pacientes_train & pacientes_test)

    print("\nANÁLISIS TERMINADO")

if __name__ == "__main__":
    main()
