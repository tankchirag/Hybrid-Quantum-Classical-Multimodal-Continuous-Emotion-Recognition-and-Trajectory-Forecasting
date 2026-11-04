# tools/inspect_omg_dataset.py

from __future__ import annotations

import pathlib
import sys

from pathlib import Path
from pprint import pprint


# ==========================================================
# Dataset Root
# ==========================================================

DATASET_ROOT = Path(
    r"D:\Datasets\OMG"
)


# ==========================================================
# Project Root
# ==========================================================

PROJECT_ROOT = (
    pathlib.Path(__file__)
    .resolve()
    .parents[1]
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


# ==========================================================
# Auditor
# ==========================================================

from datasets.audit.omg_auditor import (
    OmgAuditor,
)


# ==========================================================
# Main
# ==========================================================

def main() -> None:

    auditor = OmgAuditor(
        dataset_root=DATASET_ROOT
    )

    report = auditor.audit()

    auditor.generate_reports(
        report
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "OMG DATASET AUDIT"
    )

    print(
        "=" * 60
    )

    pprint(report)

    print(
        "\nGenerated:\n"
        "reports/omg_statistics.json\n"
    )


if __name__ == "__main__":
    main()