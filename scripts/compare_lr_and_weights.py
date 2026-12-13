import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.loader import load_canonical_data


def compute_class_weights(dataset, nb_classes: int) -> torch.Tensor:
    counts = torch.zeros(nb_classes)
    for _, target in dataset.samples:
        counts[target] += 1
    total = len(dataset)
    # Poids inversement proportionnels aux fréquences (lissés)
    weights = total / (nb_classes * counts + 1e-6)
    # Normalisation pour que la moyenne des poids soit 1.0
    weights = weights / weights.mean()
    return weights


def export_class_distribution(
    data_dir: str = "./data/Art Movement/",
    output_path: str = "./rapports/class_distribution.json",
):
    train_dt, _, _, classes, _ = load_canonical_data(data_dir=data_dir)
    weights = compute_class_weights(train_dt, len(classes))

    class_distribution = {}
    for c_idx, c_name in enumerate(classes):
        cnt = sum(1 for _, t in train_dt.samples if t == c_idx)
        class_distribution[c_name] = {
            "count": cnt,
            "percentage": round(cnt / len(train_dt) * 100.0, 2),
            "weight": round(weights[c_idx].item(), 3),
        }

    print(json.dumps(class_distribution, indent=2, ensure_ascii=False))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(class_distribution, f, indent=2, ensure_ascii=False)

    print(f"\nDistribution et poids sauvegardés dans : {out_p.resolve()}")
    return class_distribution


if __name__ == "__main__":
    export_class_distribution()
