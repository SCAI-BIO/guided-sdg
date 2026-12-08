from pathlib import Path
from typing import Any
import json
import subprocess
import shutil

import numpy as np
import pandas as pd

from agentic_synth_data.generation.strategies.base import GeneratorStrategy
from agentic_synth_data.utils import DATA_DIR, OUTPUT_DIR, SemanticTypes


class StasyStrategy(GeneratorStrategy):
    """For STaSY."""
    def prepare_metadata(self, prep_path: Path, stypes: SemanticTypes,):
        metadata_json = self._write_metadata_json(prep_path=prep_path, stypes=stypes)
        self._encode_npz(prep_path, metadata_path=metadata_json)
        return metadata_json


    def run(
        self, n_samples: int, prep_path: Path, synth_path: Path, parameters: dict[str, Any],
    ) -> tuple[Path, pd.DataFrame]:
        self._run_generator(
            n_samples=n_samples, prep_path=prep_path, synth_path=synth_path, parameters=parameters,
        )

        expected_columns = pd.read_csv(prep_path, index_col=False).columns
        synth_df = pd.read_csv(synth_path, index_col=0)
        synth_df.columns = expected_columns
        synth_df = self._decode_categories(prep_path=prep_path, synth=synth_df)

        return synth_path, synth_df


    def _write_metadata_json(self, prep_path: Path, stypes: SemanticTypes,) -> Path:
        """Store information about the prepared dataset in JSON file format for use
        of the synthetic generator tool, incorporating the defined semantic types of the data.

        Creates a JSON in data/ with the same name as the csv_path.

        Args:
            prep_path (Path): Path of the original dataset. This is used to name the JSON.
            stypes (SemanticTypes): The defined semantic types of the dataset. This is
                used to gather appropriate information in the JSON for each column.

        Returns:
            Path: Path to the generated metadata JSON file.
        """
        df = pd.read_csv(prep_path)
        json_path = prep_path.parent / f"{prep_path.stem}.json"
        columns = []

        for col in df.columns:
            stype = stypes[col]

            if stype in ("Categorical", "Boolean"):
                values = sorted(df[col].dropna().astype(str).unique().tolist())

                columns.append({
                    "name": col,
                    "type": "categorical",
                    "i2s": values,
                    "size": len(values),
                })

            elif stype in ("Float", "Integer"):
                columns.append({
                    "name": col,
                    "type": "continuous",
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                })

            elif stype == "Ordinal":
                raise ValueError(
                    f"Explicit ordering required for ordinal feature '{col}'."
                )

            metadata = {"columns": columns}

        with open(json_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"- Created JSON for generator input: {json_path}")

        return json_path


    def _encode_npz(self, prep_path: Path, metadata_path: Path) -> Path:
        """Encode the prepared dataset into STaSy's NPZ format."""
        df = pd.read_csv(prep_path)

        with open(metadata_path) as f:
            metadata = json.load(f)

        encoded_columns = []

        for col in metadata["columns"]:
            name = col["name"]

            if col["type"] == "continuous":
                values = pd.to_numeric(df[name]).to_numpy(dtype=np.float32)

            elif col["type"] in ("categorical", "ordinal"):
                mapping = {
                    value: i for i, value in enumerate(col["i2s"])
                }
                values = df[name].astype(str).map(mapping).to_numpy(dtype=np.float32)

            else:
                raise ValueError(f"Unsupported STaSy type: {col['type']}")

            if not np.isfinite(values).all():
                raise ValueError(f"Invalid values in {name}.")

            encoded_columns.append(values)

        encoded = np.column_stack(encoded_columns)

        # Split the dataset provided for generator training
        rng = np.random.default_rng(42)
        rng.shuffle(encoded)

        n_test = max(1, int(len(encoded) * 0.2))

        npz_path = prep_path.with_suffix(".npz")

        np.savez_compressed(npz_path, train=encoded[:-n_test], test=encoded[-n_test:],)

        return npz_path

    def _decode_categories(self, prep_path: Path, synth: pd.DataFrame) -> pd.DataFrame:
        with open(prep_path.with_suffix(".json")) as f:
            metadata = json.load(f)

        decoded_df = synth.copy()

        for column in metadata["columns"]:
            if column["type"] in ("categorical", "ordinal"):
                name = column["name"]
                categories = column["i2s"]

                values = pd.to_numeric(decoded_df[name]).to_numpy()

                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid values in {name}.")

                indices = np.rint(values).astype(int)

                if not np.allclose(values, indices):
                    raise ValueError(f"Non-integer category codes in {name}.")

                if ((indices < 0) | (indices >= len(categories))).any():
                    raise ValueError(f"Category codes out of range in {name}.")

                decoded_df[name] = [categories[i] for i in indices]

        return decoded_df


    def _run_generator(
        self, n_samples: int, prep_path: Path, synth_path: Path, parameters: dict[str, Any],
    ) -> Path:
        mechanism = self.generator_name

        with open(prep_path.with_suffix(".json")) as f:
            metadata = json.load(f)

        input_dim = sum(
            col["size"] if col["type"] == "categorical" else 1
            for col in metadata["columns"]
        )

        host_workdir = synth_path.parent

        workdir = (
            Path("/workspace/output") / host_workdir.resolve().relative_to(OUTPUT_DIR.resolve())
        )

        (host_workdir / "samples").mkdir(parents=True, exist_ok=True)

        command = [
            "podman", "run", "--rm",
            "-v", f"{DATA_DIR}:/opt/STaSy/tabular_datasets:z",
            "-v", f"{OUTPUT_DIR}:/workspace/output:z",
            "localhost/stasy:local",
            "--config=configs/shoppers.py",
            "--mode=train",
            f"--workdir={workdir}",
            f"--config.data.dataset={prep_path.stem}",
            f"--config.data.image_size={input_dim}",
        ]

        for key, value in parameters.items():
            command.append(f"--config.{key}={value}")

        print(f"\n{'-' * 25}Running {mechanism}{'-' * 25}")

        process = subprocess.run(command, capture_output=True, text=True,)

        if process.returncode != 0:
            raise RuntimeError(
                f"{mechanism} failed:\n{process.stdout}\n{process.stderr}"
            )

        print(process.stdout)

        source = host_workdir / "samples" / "0.csv"

        synth_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, synth_path)

        return synth_path
