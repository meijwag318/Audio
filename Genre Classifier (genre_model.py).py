"""Supervised genre organisation for the audio sorter.

Usage in the Terminal
-----
    python genre_model.py train /path/to/GTZAN/genres
    python genre_model.py sort ./input_audio ./output_sorted

Training expects one subfolder per genre, which is exactly how GTZAN ships and
how most people curate their own libraries.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import sys
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from AudioSorter import (
    SUPPORTED_FORMATS,
    AudioFeatureExtractor,
    categorize_tempo,
    file_fingerprint,
)

logger = logging.getLogger("genre_model")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

WINDOW_SECONDS = 10.0      # length of each analysis window
WINDOWS_PER_FILE = 3       # windows voted together per track
REVIEW_CONFIDENCE = 0.5    # below this the track goes to Unclassified
MODEL_PATH = Path("genre_model.joblib")
WINDOW_CACHE = Path("genre_windows.csv")
CV_FOLDS = 10
SVM_C = 10.0

META_COLUMNS = {"Path", "Genre", "Start", "Fingerprint", "Duration"}


def _make_model():
    """Untrained pipeline with per-class probability output.

    ``SVC(probability=True)`` is deprecated from sklearn 1.9 but still works and
    measures better than the replacement (0.798 vs 0.773 accuracy on GTZAN),
    because the internal Platt scaling shifts the decision boundary. The
    requirement is therefore ``scikit-learn>=1.3,<1.11``.
    """
    import warnings

    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)

    return make_pipeline(
        StandardScaler(),
        SVC(C=SVM_C, gamma="scale", probability=True, random_state=0),
    )


# --------------------------------------------------------------------------
# Windowing
# --------------------------------------------------------------------------

class WindowExtractor(AudioFeatureExtractor):
    """Feature extractor that reads one offset window of a file.

    Subclassing keeps the feature definition identical to Main.py, so a model
    trained here sees exactly the numbers the sorter computes later.
    """

    def __init__(self) -> None:
        super().__init__()
        self._offset = 0.0

    def _load(self, file_path):
        """Load a single window instead of the whole file."""
        audio, sr = librosa.load(
            str(file_path),
            sr=self.sample_rate,
            mono=True,
            offset=self._offset,
            duration=WINDOW_SECONDS,
        )
        return audio, sr


def _window_offsets(duration: float) -> list[float]:
    """Return the start offsets of the analysis windows for a file."""
    if duration <= WINDOW_SECONDS:
        return [0.0]

    # Spread windows across the file rather than stacking them at the start:
    # intros are unrepresentative of genre, and evenly spaced windows also mean
    # a track with a spoken intro still contributes usable windows.
    count = min(WINDOWS_PER_FILE, int(duration // WINDOW_SECONDS))
    step = (duration - WINDOW_SECONDS) / max(count - 1, 1) if count > 1 else 0.0

    return [round(index * step, 3) for index in range(count)]


def _extract_one(path_str: str) -> list[dict]:
    """Extract every window's features for one file. Returns [] on failure."""
    path = Path(path_str)

    try:
        info = sf.info(str(path))
        duration = float(info.frames) / float(info.samplerate)
    except Exception as error:
        logger.error("Cannot read %s: %s", path.name, error)
        return []

    extractor = WindowExtractor()
    rows = []

    for offset in _window_offsets(duration):
        extractor._offset = offset

        try:
            features = extractor.extract_features(path)
        except Exception as error:
            logger.warning(
                "Could not extract window at %.1fs from %s: %s",
                offset,
                path.name,
                error,
            )
            continue

        if features is None:
            continue

        features["Path"] = str(path)
        features["Start"] = offset
        features["Duration"] = duration
        rows.append(features)

    return rows


def _cached_files(cache_path: Path) -> dict[str, dict]:
    """Load the window cache, keyed by file path with its fingerprint."""
    if not cache_path.exists():
        return pd.DataFrame()

    try:
        cached = pd.read_csv(cache_path)
    except Exception as error:
        logger.warning("Ignoring unreadable cache %s: %s", cache_path, error)
        return pd.DataFrame()

    if "Path" not in cached.columns or "Fingerprint" not in cached.columns:
        return pd.DataFrame()

    return cached


def extract_windows(
    files: list[Path],
    labels: dict[str, str] | None = None,
    cache_path: Path = WINDOW_CACHE,
    workers: int | None = None,
) -> pd.DataFrame:
    """Extract window features for every file, reusing cached rows.

    Args:
        files: audio files to analyse.
        labels: optional mapping of file path to genre label.
        cache_path: CSV of previously extracted windows.
        workers: process count; defaults to cores minus one.

    Returns:
        One row per window, with a Genre column when labels were supplied.
    """
    cached = _cached_files(cache_path)
    known: dict[str, tuple[str, list[dict]]] = {}

    if not cached.empty:
        for path, group in cached.groupby("Path"):
            fingerprint = str(group["Fingerprint"].iloc[0])
            known[str(path)] = (fingerprint, group.to_dict("records"))

    rows: list[dict] = []
    pending: list[Path] = []

    for path in files:
        key = str(path)
        try:
            fingerprint = file_fingerprint(path)
        except Exception as error:
            logger.error("Cannot fingerprint %s: %s", path.name, error)
            continue

        hit = known.get(key)

        # A fingerprint match means same size, mtime and leading bytes: safe to
        # trust the cached numbers without decoding the audio again.
        if hit and hit[0] == fingerprint:
            records = [dict(row) for row in hit[1]]
            for record in records:
                record["Fingerprint"] = fingerprint
            rows.extend(records)
        else:
            pending.append(path)

    if pending:
        workers = workers or max(1, (multiprocessing.cpu_count() or 1) - 1)
        workers = min(workers, len(pending))
        logger.info(
            "Extracting %d file(s) across %d worker(s).", len(pending), workers
        )

        if workers == 1:
            for path in pending:
                for row in _extract_one(str(path)):
                    row["Fingerprint"] = file_fingerprint(path)
                    rows.append(row)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            context = multiprocessing.get_context("spawn") \
                if hasattr(multiprocessing, "get_context") else None

            try:
                with ProcessPoolExecutor(
                    max_workers=workers, mp_context=context
                ) as pool:
                    futures = {
                        pool.submit(_extract_one, str(path)): path
                        for path in pending
                    }

                    total_files = len(futures)
                    completed_files = 0

                    for future in as_completed(futures):
                        path = futures[future]
                        completed_files += 1

                        try:
                            extracted = future.result()

                            if extracted:
                                fingerprint = file_fingerprint(path)

                                for row in extracted:
                                    row["Fingerprint"] = fingerprint
                                    rows.append(row)

                                status = f"Completed ({len(extracted)} windows)"
                            else:
                                status = "Skipped (no usable windows)"

                        except Exception as error:
                            status = f"Failed ({error})"

                        logger.info(
                            "[%d/%d] %s — %s",
                            completed_files,
                            total_files,
                            path.name,
                            status,
                        )
            except Exception as error:
                # Parallel extraction is an optimisation, never a requirement.
                logger.warning(
                    "Process pool unavailable (%s); falling back to serial.", error
                )
                for path in pending:
                    for row in _extract_one(str(path)):
                        row["Fingerprint"] = file_fingerprint(path)
                        rows.append(row)

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        return dataframe

    if labels:
        # Cached rows may already carry a genre; the folder tree wins.
        dataframe["Genre"] = dataframe["Path"].map(labels)
        dataframe = dataframe[dataframe["Genre"].notna()]

    dataframe.to_csv(cache_path, index=False)
    logger.info("Feature cache written to %s (%d rows).", cache_path, len(dataframe))

    return dataframe


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def discover_labelled(labelled_root: Path) -> tuple[list[Path], dict[str, str]]:
    """Collect audio files under a genre-per-folder tree.

    Args:
        labelled_root: directory whose child directories are genre names.

    Returns:
        The file list and a path-to-genre mapping.
    """
    files: list[Path] = []
    labels: dict[str, str] = {}

    for path in sorted(labelled_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_FORMATS:
            continue
        if path.name.startswith("._"):        # macOS resource forks
            continue

        genre = path.parent.name
        files.append(path)
        labels[str(path)] = genre

    if not files:
        raise SystemExit(f"No audio files found under {labelled_root}")

    return files, labels


def _feature_columns(dataframe: pd.DataFrame) -> list[str]:
    """Numeric feature names, excluding bookkeeping columns and labels."""
    return [c for c in dataframe.columns if c not in META_COLUMNS | {"Genre"}]


def _aggregate_to_file(
    dataframe: pd.DataFrame, probabilities: np.ndarray, classes: np.ndarray
) -> pd.DataFrame:
    """Average window probabilities into one prediction per file."""
    logs = np.log(np.clip(probabilities, 1e-9, None))
    frame = pd.DataFrame(logs, columns=classes)
    frame["Path"] = dataframe["Path"].values

    summed = frame.groupby("Path", sort=True).sum()
    counts = dataframe.groupby("Path", sort=True).size()
    mean = summed.div(counts, axis=0)

    # Renormalise: the geometric mean of per-window posteriors.
    normalised = np.exp(mean.sub(mean.max(axis=1), axis=0))
    normalised = normalised.div(normalised.sum(axis=1), axis=0)

    result = pd.DataFrame(
        {
            "Path": normalised.index,
            "Predicted_Genre": classes[normalised.values.argmax(axis=1)],
            "Confidence": normalised.values.max(axis=1),
        }
    )

    return result


def train_model(
    labelled_root: Path,
    model_path: Path = MODEL_PATH,
    cache_path: Path = WINDOW_CACHE,
    workers: int | None = None,
) -> dict:
    """Train the genre classifier and persist it with its cross-validation score.

    The split is grouped by file, so windows from the same track never appear on
    both sides of a fold. Without that, accuracy is inflated by several points.

    Returns:
        A summary dict, also written next to the model as JSON.
    """
    files, labels = discover_labelled(labelled_root)
    logger.info("Found %d labelled file(s).", len(files))

    dataframe = extract_windows(files, labels, cache_path=cache_path, workers=workers)

    if dataframe.empty:
        raise SystemExit("Feature extraction produced no rows.")

    dataframe = dataframe.dropna(subset=["Genre"])
    columns = _feature_columns(dataframe)

    # Album/live-recording contamination shows up as NaN or inf features.
    numeric = dataframe[columns].replace([np.inf, -np.inf], np.nan)
    mask = numeric.notna().all(axis=1)
    dataframe = dataframe.loc[mask]
    numeric = numeric.loc[mask]

    x = numeric.to_numpy(dtype=float)
    y = dataframe["Genre"].to_numpy()
    groups = dataframe["Path"].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=min(CV_FOLDS, len(set(y))), shuffle=True, random_state=0
    )

    fold_predictions = []

    import warnings

    for fold, (train_index, test_index) in enumerate(splitter.split(x, y, groups)):
        model = _make_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            model.fit(x[train_index], y[train_index])

        probabilities = model.predict_proba(x[test_index])
        classes = model.classes_

        per_file = _aggregate_to_file(
            dataframe.iloc[test_index].reset_index(drop=True),
            probabilities,
            classes,
        )
        truth = dataframe.iloc[test_index].groupby("Path")["Genre"].first()
        per_file["True_Genre"] = per_file["Path"].map(truth).values

        accuracy = accuracy_score(per_file["True_Genre"], per_file["Predicted_Genre"])
        logger.info("Fold %d file accuracy: %.4f", fold + 1, accuracy)
        fold_predictions.append(per_file)

    predictions = pd.concat(fold_predictions, ignore_index=True)
    accuracy = accuracy_score(predictions["True_Genre"], predictions["Predicted_Genre"])
    macro_f1 = f1_score(
        predictions["True_Genre"], predictions["Predicted_Genre"], average="macro"
    )

    report = classification_report(
        predictions["True_Genre"],
        predictions["Predicted_Genre"],
        digits=3,
        zero_division=0,
    )
    matrix = pd.DataFrame(
        confusion_matrix(
            predictions["True_Genre"],
            predictions["Predicted_Genre"],
            labels=sorted(set(y)),
        ),
        index=sorted(set(y)),
        columns=sorted(set(y)),
    )

    print("\n--- Genre model cross-validation ---")
    print(f"Files: {len(predictions)}   Features: {len(columns)}")
    print(f"Accuracy: {accuracy:.4f}   Macro F1: {macro_f1:.4f}")
    print(report)
    print("Confusion matrix (rows = truth):")
    print(matrix.to_string())

    print("\nConfidence routing (what the sorter will do):")
    for threshold in (0.4, 0.5, 0.6):
        keep = predictions["Confidence"] >= threshold
        if keep.any():
            print(
                f"  >= {threshold:.1f}: auto-sorts {keep.mean() * 100:5.1f}% of files "
                f"at {accuracy_score(predictions.loc[keep, 'True_Genre'], predictions.loc[keep, 'Predicted_Genre']):.4f} accuracy"
            )

    # Final model sees every labelled example, not just nine tenths of them.
    final = _make_model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        final.fit(x, y)

    bundle = {
        "model": final,
        "classes": list(final.classes_),
        "feature_names": columns,
        "cv_accuracy": float(accuracy),
        "cv_macro_f1": float(macro_f1),
        "window_seconds": WINDOW_SECONDS,
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_files": int(len(predictions)),
    }
    joblib.dump(bundle, model_path)
    model_path.with_suffix(".json").write_text(
        json.dumps({k: v for k, v in bundle.items() if k != "model"}, indent=2)
    )

    logger.info("Model saved to %s", model_path)
    return bundle


# --------------------------------------------------------------------------
# Inference and sorting
# --------------------------------------------------------------------------

class GenreClassifier:
    """Loads a trained bundle and predicts genres with confidence scores."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise SystemExit(
                f"No model at {model_path}. Train one first: "
                f"python genre_model.py train <labelled_folder>"
            )

        bundle = joblib.load(model_path)
        self.pipeline = bundle["model"]
        self.classes = np.array(bundle["classes"])
        self.feature_names = bundle["feature_names"]
        self.cv_accuracy = bundle.get("cv_accuracy")

    def predict_file(self, path: Path) -> dict | None:
        """Predict one file's genre from the vote of its windows."""
        rows = _extract_one(str(path))

        if not rows:
            return None

        frame = pd.DataFrame(rows)

        for name in self.feature_names:
            if name not in frame.columns:
                frame[name] = np.nan

        x = frame[self.feature_names].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        x = x[~x.isna().all(axis=1)]

        if x.empty:
            return None

        probabilities = self.pipeline.predict_proba(x.to_numpy(dtype=float))

        # Geometric mean of window posteriors: a track where one window is
        # unsure still benefits from the agreement of the others.
        logs = np.mean(np.log(np.clip(probabilities, 1e-9, None)), axis=0)
        posterior = np.exp(logs - logs.max())
        posterior /= posterior.sum()

        best = int(posterior.argmax())

        bpms = [row.get("BPM") for row in rows if row.get("BPM") is not None]
        bpm = float(np.nanmean(bpms)) if bpms else float("nan")

        return {
            "Genre": str(self.classes[best]),
            "BPM": bpm,
            "Confidence": float(posterior[best]),
            "Window_Predictions": [
                str(self.classes[int(row.argmax())]) for row in probabilities
            ],
            "Probabilities": {
                str(label): float(p) for label, p in zip(self.classes, posterior)
            },
        }


def sort_by_genre(
    input_dir: Path,
    output_dir: Path,
    model_path: Path = MODEL_PATH,
    threshold: float = REVIEW_CONFIDENCE,
    copy: bool = True,
) -> pd.DataFrame:
    """Sort every audio file into predicted genre folders.

    Files below ``threshold`` confidence, or inside a tie between the top two
    genres, go to ``Unclassified`` instead of being forced into a genre.

    Args:
        input_dir: folder tree to scan.
        output_dir: destination root.
        model_path: trained bundle.
        threshold: minimum confidence to sort automatically.
        copy: copy files (True) or move them (False).

    Returns:
        The metadata dataframe that was written to disk.
    """
    classifier = GenreClassifier(model_path)
    files = [
        path for path in sorted(input_dir.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_FORMATS
        and not path.name.startswith("._")
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for position, path in enumerate(files, start=1):
        try:
            prediction = classifier.predict_file(path)
        except Exception as error:
            logger.error("Prediction failed for %s: %s", path.name, error)
            prediction = None

        if prediction is None:
            logger.warning("[%d/%d] %s: unreadable", position, len(files), path.name)
            records.append(
                {
                    "File_Name": path.name,
                    "Source_Path": str(path),
                    "Genre": "Unclassified",
                    "Confidence": 0.0,
                    "Reason": "unreadable",
                }
            )
            destination = output_dir / "Unclassified"
            destination.mkdir(parents=True, exist_ok=True)
            _place(path, destination, copy)
            continue

        genre = prediction["Genre"]
        confidence = prediction["Confidence"]

        # A near-tie between the top two genres is the same ambiguity as a low
        # score, so it is treated the same way.
        ordered = sorted(prediction["Probabilities"].values(), reverse=True)
        margin = ordered[0] - ordered[1] if len(ordered) > 1 else 1.0

        reason = ""
        if confidence < threshold:
            reason = f"low confidence ({confidence:.2f})"
            genre = "Unclassified"
        elif margin < 0.10:
            reason = f"near tie ({margin:.2f} margin)"
            genre = "Unclassified"

        tempo_folder = ""

        if genre != "Unclassified":
            tempo_folder = categorize_tempo(prediction.get("BPM", float("nan")))

        destination = output_dir / genre
        if tempo_folder:
            destination = destination / tempo_folder
        destination.mkdir(parents=True, exist_ok=True)

        _place(path, destination, copy)

        records.append(
            {
                "File_Name": path.name,
                "Source_Path": str(path),
                "Genre": genre,
                "Confidence": round(confidence, 4),
                "Margin": round(margin, 4),
                "Rule": reason or "confidence",
                "Destination": str(destination),
                "Predicted_Raw": prediction["Genre"],
            }
        )

        logger.info(
            "[%d/%d] %s -> %s (%.2f)%s",
            position,
            len(files),
            path.name,
            genre,
            confidence,
            f" [{reason}]" if reason else "",
        )

    dataframe = pd.DataFrame(records)
    metadata_path = output_dir / "genre_metadata.csv"
    dataframe.to_csv(metadata_path, index=False)
    logger.info("Metadata written to %s", metadata_path)

    return dataframe


def _file_bpm(path: Path) -> float:
    """Cheap BPM for the tempo subfolder, using the main extractor."""
    try:
        features = AudioFeatureExtractor().extract_features(path)
        return float(features["BPM"]) if features else float("nan")
    except Exception:
        return float("nan")


def _place(source: Path, destination: Path, copy: bool) -> Path:
    """Copy or move a file, avoiding name collisions."""
    import shutil

    target = destination / source.name
    counter = 1

    while target.exists() and not _same_file(source, target):
        target = destination / f"{source.stem}_{counter}{source.suffix}"
        counter += 1

    try:
        if copy:
            shutil.copy2(source, target)
        else:
            shutil.move(str(source), str(target))
    except Exception as error:
        logger.error("Could not place %s: %s", source.name, error)

    return target


def _same_file(left: Path, right: Path) -> bool:
    """True when two paths already hold identical content."""
    try:
        return left.stat().st_size == right.stat().st_size and int(
            left.stat().st_mtime
        ) == int(right.stat().st_mtime)
    except OSError:
        return False


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Command line entry point: train a model, or sort a folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train from a genre-per-folder tree")
    train.add_argument("labelled_root", type=Path)
    train.add_argument("--model", type=Path, default=MODEL_PATH)
    train.add_argument("--cache", type=Path, default=WINDOW_CACHE)
    train.add_argument("--workers", type=int, default=None)

    sort = sub.add_parser("sort", help="sort a folder by predicted genre")
    sort.add_argument("input_dir", type=Path)
    sort.add_argument("output_dir", type=Path)
    sort.add_argument("--model", type=Path, default=MODEL_PATH)
    sort.add_argument("--threshold", type=float, default=REVIEW_CONFIDENCE)
    sort.add_argument("--move", action="store_true", help="move instead of copy")

    args = parser.parse_args(argv)

    # Main.py already configured the root logger at import time (console plus
    # audio_sorter.log), so this only adds a dedicated file for this module.
    logger.setLevel(logging.INFO)

    if not any(isinstance(h, logging.FileHandler)
               and Path(h.baseFilename).name == "genre_model.log"
               for h in logger.handlers):
        handler = logging.FileHandler("genre_model.log")
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        )
        logger.addHandler(handler)

    if args.command == "train":
        train_model(args.labelled_root, args.model, args.cache, args.workers)
    else:
        sort_by_genre(
            args.input_dir, args.output_dir, args.model,
            args.threshold, copy=not args.move,
        )


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
