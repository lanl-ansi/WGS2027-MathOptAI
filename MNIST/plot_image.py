import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from torchvision.datasets import MNIST


def main():
    parser = argparse.ArgumentParser(description="Save an MNIST training image as an SVG.")
    parser.add_argument("index", type=int, help="one-based image index (1 is the first image)")
    parser.add_argument("--dry-run", action="store_true", help="preview the image without saving")
    args = parser.parse_args()

    directory = Path(__file__).resolve().parent
    dataset = MNIST(root=directory, train=True)
    if not 1 <= args.index <= len(dataset):
        parser.error(f"image index must be between 1 and {len(dataset)}")
    image, label = dataset[args.index - 1]
    print(label)

    fig, ax = plt.subplots()
    plt.axis("off")
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    fig.tight_layout()
    if args.dry_run:
        plt.show()
    else:
        fig.savefig(directory / f"image{args.index}.svg")


if __name__ == "__main__":
    main()
