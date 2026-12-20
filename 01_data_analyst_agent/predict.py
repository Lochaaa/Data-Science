"""Score new data with a model downloaded from the workbench's Trainer page.

    python predict.py model.joblib new_data.csv                  # writes new_data_predictions.csv
    python predict.py model.joblib new_data.xlsx -o scored.csv

The file is read the same way the app reads uploads (note lines, separators, Excel sheets),
then encoded with the feature steps learned during training.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from loaders import read_upload
from trainer import load_bundle, predict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()
    b = load_bundle(args.model)
    path = Path(args.data)
    table = read_upload(path.name, path.read_bytes())[0]
    out = predict(b, table.df)
    dest = Path(args.out) if args.out else path.with_name(f"{path.stem}_predictions.csv")
    out.to_csv(dest, index=False)
    print(f"{b['model_name']} predicting '{b['target']}' ({b['task']}); {len(out):,} rows scored -> {dest}")


if __name__ == "__main__":
    main()
