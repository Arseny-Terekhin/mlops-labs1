from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import COLUMNS
from src.utils import ensure_parent, get_logger, load_params

log = get_logger("ingest")


def main() -> None:
    params = load_params()
    ingest = params["ingest"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=ingest["fraction"])
    parser.add_argument("--source", type=Path, default=Path(ingest["source"]))
    parser.add_argument("--out", type=Path, default=Path(params["data"]["raw"]))
    args = parser.parse_args()

    if not 0 < args.fraction <= 1:
        raise ValueError("--fraction должна лежать в диапазоне (0, 1]")

    source = pd.read_csv(
        args.source,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        keep_default_na=False,
    )
    order = np.random.default_rng(int(ingest["seed"])).permutation(len(source))
    size = int(len(source) * args.fraction)
    sliced = source.iloc[np.sort(order[:size])]

    sliced.to_csv(ensure_parent(args.out), index=False)
    log.info(
        "выгрузка %.0f%% набора: %d из %d строк -> %s",
        args.fraction * 100,
        len(sliced),
        len(source),
        args.out,
    )


if __name__ == "__main__":
    main()
