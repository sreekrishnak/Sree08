
import torch
from ultralytics import YOLO

def main():

    print("=" * 50)
    print("YOLO26m PPE DETECTION - GPU TRAINING")
    print("=" * 50)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    DATASET = r"E:\CNN\PPE_COMBINED\data.yaml"

    print("\nLoading YOLO26m...")

    model = YOLO("yolo26m.pt")

    print("Model loaded successfully!")

    print("\nStarting GPU training...")

    model.train(
        data=DATASET,
        epochs=100,
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        project="runs/PPE",
        name="YOLO26m_GPU",
        exist_ok=True,
        patience=25,
        save=True,
        plots=True,
        amp=True,
        cache=False
    )

    print("\nTraining completed!")

    print("Best model:")
    print(r"E:\CNN\runs\PPE\YOLO26m_GPU\weights\best.pt")


if __name__ == "__main__":
    main()
