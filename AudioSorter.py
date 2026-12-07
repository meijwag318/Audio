"""
Audio Similarity Sorter
=======================
Performance
-----------
The dominant saving is dropping HPSS (percussive/harmonic separation), which
was 92% of runtime and changed no tempo estimate. Knobs, in order of impact:

    AUDIO_DURATION    30 s analysed per track (10 s is usually enough)
    SAMPLE_RATE       22050; 11025 is ~2x faster if you only need tempo
    MAX_WORKERS       0 = cores-1; set 1 to be gentle, or N to force N
    PARALLEL_MIN_FILES below this, process startup costs more than it saves

Re-runs are near-instant: features are cached by path + size + mtime, so only
new or modified files are analysed. First run over a large library is the only
expensive one.
"""

import hashlib
import logging
import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from threadpoolctl import threadpool_limits

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler

import matplotlib

matplotlib.use("Agg")  # never block on a GUI window

import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_DIR = Path("./input_audio")
OUTPUT_DIR = Path("./output_sorted")

SAMPLE_RATE = 22050
HOP_LENGTH = 512
N_FFT = 2048

# Length of audio actually analysed, and how much of the track is scanned to
# find that window. Loading a longer scan costs little; it avoids analysing an
# intro.
AUDIO_DURATION = 30.0
AUDIO_SCAN_SECONDS = 60.0

# Parallel extraction. 0 = one worker per CPU (the main process only waits).
# Set to 1 to run everything in-process.
MAX_WORKERS = 0

# Below this many files, the cost of starting worker processes (each one
# re-imports librosa and warms up numba, ~1-2 s) exceeds the savings. Measured
# on 18 files, parallel was slower than serial.
PARALLEL_MIN_FILES = 40

# Tempo folding range. Estimates outside this range are doubled or halved.
MIN_BPM = 60.0
MAX_BPM = 200.0
MAX_TEMPO = 260.0  # upper bound passed to the tempo estimator

# Tempo is measured from the kick/bass band. Full-band onset detection locks
# onto hi-hats and snares and reports double tempo on most four-to-the-floor
# material, which is the single biggest source of BPM error.
TEMPO_BAND_HZ = 250.0

# Clustering
N_CLUSTERS = None  # None -> choose k by silhouette score
MAX_CLUSTERS = 10
MAX_PCA_COMPONENTS = 12
REVIEW_Z_SCORE = 2.5  # distance-to-centroid outlier threshold (robust z)

# Set True to move files instead of copying them.
MOVE_FILES = False

# Feature groups. Each group is scaled independently, then weighted so that
# tempo-led grouping is not swamped by the much larger timbre block.
FEATURE_GROUPS = {
    "rhythm": [
        "BPM", "Onset_Rate", "Pulse_Clarity", "Tempo_Confidence",
    ],
    "energy": [
        "RMS_Mean", "RMS_Std", "Dynamic_Range_DB", "Crest_Factor",
    ],
    "timbre": [
        "Spectral_Centroid", "Spectral_Bandwidth", "Spectral_Rolloff",
        "Spectral_Flatness", "Zero_Crossing_Rate",
        "MFCC_1_Mean", "MFCC_2_Mean", "MFCC_3_Mean", "MFCC_4_Mean",
        "MFCC_5_Mean", "MFCC_6_Mean", "MFCC_7_Mean", "MFCC_8_Mean",
        "MFCC_9_Mean", "MFCC_10_Mean", "MFCC_11_Mean", "MFCC_12_Mean",
        "MFCC_13_Mean",
        "MFCC_1_Std", "MFCC_2_Std", "MFCC_3_Std", "MFCC_4_Std",
        "MFCC_5_Std",
        "Contrast_1", "Contrast_2", "Contrast_3", "Contrast_4",
        "Contrast_5", "Contrast_6", "Contrast_7",
    ],
    "harmony": [
        "Chroma_1_Mean", "Chroma_2_Mean", "Chroma_3_Mean", "Chroma_4_Mean",
        "Chroma_5_Mean", "Chroma_6_Mean", "Chroma_7_Mean", "Chroma_8_Mean",
        "Chroma_9_Mean", "Chroma_10_Mean", "Chroma_11_Mean", "Chroma_12_Mean",
        "Tonnetz_1", "Tonnetz_2", "Tonnetz_3", "Tonnetz_4", "Tonnetz_5",
        "Tonnetz_6",
    ],
}

# Rhythm carries the heaviest weight because tempo is the characteristic users
# ask for first; harmony is the least reliable across keys and transpositions.
GROUP_WEIGHTS = {
    "rhythm": 2.4,
    "energy": 1.0,
    "timbre": 1.0,
    "harmony": 0.4,
}

SUPPORTED_FORMATS = {".wav", ".mp3", ".flac"}

CACHE_PATH = OUTPUT_DIR / "features_cache.csv"


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("audio_sorter.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)


# ==========================================
# HELPERS
# ==========================================

def fold_tempo(bpm):
    """Fold a tempo estimate into [MIN_BPM, MAX_BPM) by octave transposition.

    Tempo detectors routinely report double or half the perceived tempo
    (85 BPM read as 170, or 174 read as 87). Bringing estimates into one octave
    stops those tracks from being split into unrelated folders.
    """
    if not np.isfinite(bpm) or bpm <= 0:
        return float("nan")

    while bpm < MIN_BPM:
        bpm *= 2.0

    while bpm >= MAX_BPM:
        bpm /= 2.0

    return float(bpm)


def file_fingerprint(path):
    """Cheap identity for a file: first megabyte hash plus size and mtime."""
    digest = hashlib.md5()

    with open(path, "rb") as handle:
        digest.update(handle.read(1024 * 1024))

    stat = path.stat()

    return f"{digest.hexdigest()}-{stat.st_size}-{int(stat.st_mtime)}"


def categorize_tempo(bpm, width=20.0):
    """Return a tempo folder name like '120-139_BPM'.

    Uses consistent 20 BPM bands anchored at MIN_BPM, so labels stay stable
    across runs instead of shifting with the data.
    """
    if not np.isfinite(bpm) or bpm <= 0:
        return "Unknown_BPM"

    low = int(np.floor(bpm / width) * width)
    high = low + int(width) - 1

    return f"{low:03d}-{high:03d}_BPM"


# ==========================================
# PART 1: AUDIO FEATURE EXTRACTION
# ==========================================

class AudioFeatureExtractor:
    """Extract tempo, energy, timbral and harmonic features from one file."""

    def __init__(self, sample_rate=SAMPLE_RATE):
        self.sample_rate = sample_rate

    # ---------- internal steps ----------

    def _load(self, file_path):
        """Load mono audio at a fixed rate, decoding only what is needed.

        For long tracks the decoder starts partway in rather than decoding the
        whole file and throwing most of it away, which is the dominant cost on
        MP3 and FLAC libraries.
        """
        offset = 0.0
        duration = AUDIO_SCAN_SECONDS

        try:
            info = sf.info(str(file_path))
            total = info.frames / max(info.samplerate, 1)

            if total > AUDIO_SCAN_SECONDS:
                # Skip the intro, then take the scan window.
                offset = min(0.15 * total, 120.0)
                duration = min(AUDIO_SCAN_SECONDS, max(AUDIO_DURATION, total - offset))
            else:
                duration = total
        except Exception:
            pass

        audio, sr = librosa.load(
            str(file_path),
            sr=self.sample_rate,
            mono=True,
            offset=offset,
            duration=duration,
            res_type="kaiser_fast",  # much faster, negligible quality loss
        )

        if audio.size == 0:
            raise ValueError("Audio file is empty.")

        return audio, sr

    def _select_window(self, audio, sr):
        """Return the loudest contiguous window of AUDIO_DURATION seconds.

        The first 30 s of a track is often silence, a fade-in, or a sparse
        intro, all of which corrupt tempo and loudness features.
        """
        frame = 2048

        if audio.size <= int(AUDIO_DURATION * sr):
            return audio

        rms = librosa.feature.rms(y=audio, frame_length=frame, hop_length=HOP_LENGTH)[0]
        frames_per_second = sr / HOP_LENGTH
        window = max(1, int(AUDIO_DURATION * frames_per_second))

        if rms.size <= window:
            return audio

        cumulative = np.cumsum(np.insert(rms, 0, 0.0))
        energy = cumulative[window:] - cumulative[:-window]
        start_frame = int(np.argmax(energy))

        start = int(start_frame * HOP_LENGTH)
        end = start + int(AUDIO_DURATION * sr)

        return audio[start:end]

    @staticmethod
    def _low_band_onset(spectrum, sr):
        """Onset envelope for the kick/bass band of a magnitude spectrum.

        Deliberately computed by band-limiting the plain STFT rather than by
        running HPSS first. Percussive/harmonic separation cost ~2.5 s per file
        and changed no tempo estimate in testing; the mel filterbank gives the
        same isolation for a fraction of the cost.
        """
        mel = librosa.feature.melspectrogram(S=spectrum ** 2, sr=sr, n_mels=64)
        freqs = librosa.mel_frequencies(n_mels=64, fmin=0.0, fmax=sr / 2)

        if not np.any(freqs <= TEMPO_BAND_HZ):
            return None

        return librosa.onset.onset_strength(
            S=librosa.power_to_db(mel[freqs <= TEMPO_BAND_HZ]),
            sr=sr,
            hop_length=HOP_LENGTH,
        )

    def _estimate_tempo(self, onset_env, low_env, sr, duration):
        """Estimate tempo from beat tracking on the kick band.

        Falls back to the full-band envelope for material without a clear low
        end (ambient, strings, solo piano).
        """
        beats_per_second = sr / HOP_LENGTH

        if low_env is not None and np.mean(low_env) > 0.15 * np.mean(onset_env):
            tempo_env = low_env
        else:
            tempo_env = onset_env

        try:
            frame_tempi = librosa.feature.rhythm.tempo(
                onset_envelope=tempo_env,
                sr=sr,
                hop_length=HOP_LENGTH,
                max_tempo=MAX_TEMPO,
                aggregate=np.mean,
            )
            grid_bpm = float(np.atleast_1d(frame_tempi)[0])
        except Exception:
            grid_bpm = float("nan")

        try:
            _, beats = librosa.beat.beat_track(
                onset_envelope=tempo_env,
                sr=sr,
                hop_length=HOP_LENGTH,
                trim=False,
                units="frames",
            )

            if len(beats) >= 4:
                intervals = np.diff(beats) / beats_per_second
                intervals = intervals[intervals > 0]

                beat_bpm = (
                    60.0 / float(np.median(intervals))
                    if intervals.size
                    else float("nan")
                )
            else:
                beat_bpm = float("nan")
        except Exception:
            beat_bpm = float("nan")

        # If both agree within 5%, average them in log space. Otherwise trust the
        # prior-regularised grid estimate, which is more stable on syncopated
        # material.
        if np.isfinite(grid_bpm) and np.isfinite(beat_bpm):
            ratio = beat_bpm / grid_bpm

            if 0.95 <= ratio <= 1.05:
                bpm = float(np.exp((np.log(grid_bpm) + np.log(beat_bpm)) / 2))
            else:
                bpm = grid_bpm
        elif np.isfinite(beat_bpm):
            bpm = beat_bpm
        elif np.isfinite(grid_bpm):
            bpm = grid_bpm
        else:
            bpm = float("nan")

        # Confidence: how closely the two independent estimates agree.
        if np.isfinite(grid_bpm) and np.isfinite(beat_bpm) and bpm > 0:
            confidence = float(
                max(0.0, 1.0 - abs(np.log2(beat_bpm / grid_bpm)))
            )
        else:
            confidence = 0.0

        onset_rate = 0.0

        try:
            onsets = librosa.onset.onset_detect(
                onset_envelope=onset_env,
                sr=sr,
                hop_length=HOP_LENGTH,
                units="time",
            )
            onset_rate = float(len(onsets) / max(duration, 1e-6))
        except Exception:
            pass

        return fold_tempo(bpm), bpm, confidence, onset_rate

    # ---------- public API ----------

    def extract_features(self, file_path):
        """Extract a feature dict, or None if the file cannot be read."""
        try:
            audio, sr = self._load(file_path)
            audio = self._select_window(audio, sr)

            # Peak-normalise so loudness differences between masters do not leak
            # into timbre features (absolute loudness is kept separately).
            peak = float(np.max(np.abs(audio)))

            if peak > 0:
                audio_unit = audio / peak
            else:
                audio_unit = audio

            duration = len(audio) / sr

            onset_env = librosa.onset.onset_strength(
                y=audio_unit, sr=sr, hop_length=HOP_LENGTH
            )

            # ---- spectrum ----
            spectrum = np.abs(
                librosa.stft(audio_unit, n_fft=N_FFT, hop_length=HOP_LENGTH)
            )

            low_env = self._low_band_onset(spectrum, sr)

            bpm, bpm_raw, tempo_confidence, onset_rate = self._estimate_tempo(
                onset_env, low_env, sr, duration
            )

            centroid = librosa.feature.spectral_centroid(S=spectrum, sr=sr)
            bandwidth = librosa.feature.spectral_bandwidth(S=spectrum, sr=sr)
            rolloff = librosa.feature.spectral_rolloff(S=spectrum, sr=sr)
            flatness = librosa.feature.spectral_flatness(S=spectrum)
            contrast = librosa.feature.spectral_contrast(S=spectrum, sr=sr)
            zero_crossing = librosa.feature.zero_crossing_rate(
                audio_unit, hop_length=HOP_LENGTH
            )

            # ---- MFCC from a log-mel spectrogram ----
            mel = librosa.feature.melspectrogram(
                S=spectrum ** 2, sr=sr, n_mels=64
            )
            mfcc = librosa.feature.mfcc(
                S=librosa.power_to_db(mel), n_mfcc=13
            )

            # ---- harmonic content ----
            # Taken from the full spectrum: HPSS here cost another ~1.3 s per
            # file for a marginal chroma improvement, and chroma is the lowest
            # weighted feature group.
            chroma = librosa.feature.chroma_stft(S=spectrum, sr=sr)
            chroma = librosa.util.normalize(chroma, axis=0)  # per-frame
            tonnetz = librosa.feature.tonnetz(chroma=chroma)

            # ---- energy ----
            rms = librosa.feature.rms(
                y=audio_unit, frame_length=N_FFT, hop_length=HOP_LENGTH
            )[0]
            rms_db = librosa.amplitude_to_db(rms + 1e-10, ref=np.max)

            # ---- pulse clarity from the tempogram ----
            try:
                tempogram = librosa.feature.tempogram(
                    onset_envelope=onset_env, sr=sr, hop_length=HOP_LENGTH
                )
                pulse = float(
                    np.mean(
                        tempogram.max(axis=0)
                        / (tempogram.sum(axis=0) + 1e-9)
                    )
                )
            except Exception:
                pulse = 0.0

            features = {
                "BPM": bpm,
                "BPM_Raw": bpm_raw,
                "Tempo_Confidence": tempo_confidence,
                "Onset_Rate": onset_rate,
                "Pulse_Clarity": pulse,
                "RMS_Mean": float(np.mean(rms)),
                "RMS_Std": float(np.std(rms)),
                "Dynamic_Range_DB": float(
                    np.percentile(rms_db, 95) - np.percentile(rms_db, 5)
                ),
                "Crest_Factor": float(np.max(np.abs(audio_unit)) / (np.mean(rms) + 1e-9)),
                "Spectral_Centroid": float(np.mean(centroid)),
                "Spectral_Bandwidth": float(np.mean(bandwidth)),
                "Spectral_Rolloff": float(np.mean(rolloff)),
                "Spectral_Flatness": float(np.mean(flatness)),
                "Zero_Crossing_Rate": float(np.mean(zero_crossing)),
            }

            for index in range(13):
                features[f"MFCC_{index + 1}_Mean"] = float(np.mean(mfcc[index]))

            for index in range(5):
                features[f"MFCC_{index + 1}_Std"] = float(np.std(mfcc[index]))

            for index in range(7):
                features[f"Contrast_{index + 1}"] = float(np.mean(contrast[index]))

            for index in range(12):
                features[f"Chroma_{index + 1}_Mean"] = float(np.mean(chroma[index]))

            for index in range(6):
                features[f"Tonnetz_{index + 1}"] = float(np.mean(tonnetz[index]))

            if not np.all(np.isfinite(list(features.values()))):
                raise ValueError("Invalid numerical features detected.")

            return features

        except Exception as error:
            logger.error(
                "Feature extraction failed for %s: %s", file_path.name, error
            )
            return None


# ==========================================
# PART 2: AUDIO INGESTION
# ==========================================

# Process-pool workers need module-level state: a spawned process re-imports
# this module, so the extractor cannot be pickled out to it.
_WORKER_EXTRACTOR = None
_WORKER_LIMITS = None


def _init_worker():
    """One-time setup per worker process."""
    global _WORKER_EXTRACTOR, _WORKER_LIMITS

    # Stop BLAS/OpenMP from spawning threads inside every worker; with N
    # processes that oversubscribes the CPU and makes the pool slower than
    # running serially.
    _WORKER_LIMITS = threadpool_limits(limits=1)
    _WORKER_EXTRACTOR = AudioFeatureExtractor()


def _extract_one(file_path):
    """Pool entry point: returns (path string, features or None)."""
    return str(file_path), _WORKER_EXTRACTOR.extract_features(file_path)


class AudioIngestion:
    """Find supported audio files, extract features, and cache the results."""

    def __init__(self, input_dir, extractor=None):
        self.input_dir = input_dir
        self.extractor = extractor or AudioFeatureExtractor()

    def _scan(self):
        files = []

        for path in self.input_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_FORMATS:
                continue

            # Never re-ingest our own output if it lives inside the input tree.
            try:
                path.relative_to(OUTPUT_DIR)
                continue
            except ValueError:
                pass

            files.append(path)

        return sorted(files)

    def _load_cache(self):
        if not CACHE_PATH.exists():
            return {}

        try:
            cached = pd.read_csv(CACHE_PATH)
            return {
                row["File_Path"]: row
                for _, row in cached.iterrows()
            }
        except Exception:
            logger.warning("Feature cache unreadable; rebuilding.")
            return {}

    @staticmethod
    def _serial_extract(extractor, pending):
        return {str(path): extractor.extract_features(path) for path in pending}

    def _extract_pending(self, pending):
        """Extract features for the given files, in parallel when worthwhile."""
        if not pending:
            return {}

        # Leave one core for the rest of the machine; a fully saturated CPU is
        # what makes a laptop feel unusable during a sort.
        available = max(1, (os.cpu_count() or 1) - 1)
        workers = MAX_WORKERS or min(len(pending), available)

        # Threads do not help here: librosa's per-frame numpy work holds the
        # GIL, and measured throughput was slightly worse than serial.
        if workers <= 1 or len(pending) < PARALLEL_MIN_FILES:
            return self._serial_extract(self.extractor, pending)

        logger.info("Extracting %d files with %d workers.", len(pending), workers)

        try:
            context = multiprocessing.get_context("fork")
        except ValueError:
            context = None

        try:
            results = {}

            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=context,
                initializer=_init_worker,
            ) as pool:
                futures = {pool.submit(_extract_one, path): path for path in pending}

                for future in as_completed(futures):
                    path, features = future.result()
                    results[path] = features

            if len(results) == len(pending):
                return results
        except Exception as error:
            # Sandboxes, frozen executables, and some Windows setups block
            # process pools. Fall back rather than failing the whole run.
            logger.warning(
                "Parallel extraction unavailable (%s); continuing serially.",
                type(error).__name__,
            )

        return self._serial_extract(self.extractor, pending)

    def process_audio_files(self):
        """Extract features for every readable file (single pass)."""
        audio_files = self._scan()
        logger.info("Found %d audio files.", len(audio_files))

        cache = self._load_cache()
        records = []
        failures = []

        # Decide what actually needs analysing before spawning any workers.
        cached_features = {}
        pending = []

        for file_path in audio_files:
            fingerprint = file_fingerprint(file_path)
            cached = cache.get(str(file_path))

            if cached is not None and cached.get("Fingerprint") == fingerprint:
                cached_features[str(file_path)] = {
                    key: float(cached[key])
                    for key in cached.index
                    if key.startswith(("BPM", "Tempo", "Onset", "Pulse", "RMS",
                                        "Dynamic", "Crest", "Spectral",
                                        "Zero", "MFCC", "Contrast", "Chroma",
                                        "Tonnetz"))
                }
            else:
                pending.append(file_path)

        if cached_features:
            logger.info("Reused cached features for %d files.", len(cached_features))

        fresh_features = self._extract_pending(pending)

        for position, file_path in enumerate(audio_files, start=1):
            stat = file_path.stat()
            fingerprint = file_fingerprint(file_path)

            features = cached_features.get(str(file_path))
            features = features if features is not None else fresh_features.get(
                str(file_path)
            )

            if features is None:
                failures.append(
                    {
                        "File_Name": file_path.name,
                        "File_Path": str(file_path),
                        "Reason": "unreadable or invalid features",
                    }
                )
                continue

            if str(file_path) in fresh_features:
                logger.info(
                    "[%d/%d] %s (%.1f BPM)",
                    position,
                    len(audio_files),
                    file_path.name,
                    features["BPM"],
                )

            relative_path = file_path.relative_to(self.input_dir)
            original_genre = (
                relative_path.parts[0] if len(relative_path.parts) > 1 else "Unlabeled"
            )

            records.append(
                {
                    "File_Name": file_path.name,
                    "File_Path": str(file_path),
                    "Original_Genre": original_genre,
                    "Fingerprint": fingerprint,
                    "File_Size": stat.st_size,
                    "Modified_UTC": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(timespec="seconds"),
                    **features,
                }
            )

        if failures:
            pd.DataFrame(failures).to_csv(
                OUTPUT_DIR / "extraction_failures.csv", index=False
            )
            logger.warning("%d files could not be processed.", len(failures))

        return pd.DataFrame(records)


# ==========================================
# PART 3: SIMILARITY CLUSTERING
# ==========================================

class AudioClustering:
    """Scale grouped features, reduce dimensionality, then cluster."""

    def _build_matrix(self, dataframe):
        """Robust-scale each group, equalise group size, apply group weights."""
        blocks = []

        for group, columns in FEATURE_GROUPS.items():
            present = [column for column in columns if column in dataframe.columns]

            if not present:
                continue

            values = dataframe[present].to_numpy(dtype=float)
            scaled = RobustScaler().fit_transform(values)

            # Divide by sqrt(dimension) so a 31-column timbre block does not
            # dominate a 4-column rhythm block by sheer size.
            scaled /= np.sqrt(scaled.shape[1])
            scaled *= GROUP_WEIGHTS.get(group, 1.0)

            blocks.append(scaled)

        return np.hstack(blocks) if blocks else np.empty((len(dataframe), 0))

    @staticmethod
    def _reduce(matrix, n_samples):
        """Project onto the main principal components.

        Deliberately not whitened: with a few dozen tracks, whitening gives
        low-variance (noise) components the same weight as the dominant ones
        and clustering quality collapses. Keeping the original variance means
        the directions that actually separate the library dominate distance.
        """
        # Roughly one component per three tracks keeps silhouette scores
        # meaningful; otherwise high-dimensional noise inflates k.
        max_components = max(
            1, min(MAX_PCA_COMPONENTS, n_samples // 3, n_samples - 1, matrix.shape[1])
        )

        pca = PCA(n_components=max_components, whiten=False, random_state=42)
        reduced = pca.fit_transform(matrix)

        # Keep all retained components. Trimming to ~90% variance sounds
        # principled but drops the mid-ranked components that carry much of the
        # genre/timbre separation when features are correlated.
        logger.info(
            "PCA kept %d components (%.1f%% variance).",
            reduced.shape[1],
            100.0 * pca.explained_variance_ratio_.sum(),
        )

        return reduced

    def cluster_audio(self, dataframe):
        """Assign clusters and per-file confidence distances.

        Always returns (dataframe, matrix, centroids); the caller no longer has
        to guess whether clustering ran.
        """
        dataframe = dataframe.copy()

        if len(dataframe) < 2:
            logger.warning("At least two valid files are needed for clustering.")
            dataframe["Cluster"] = 0
            dataframe["Cluster_Distance"] = 0.0
            return dataframe, None, None

        matrix = self._build_matrix(dataframe)

        if matrix.size == 0:
            logger.warning("No usable feature columns; skipping clustering.")
            dataframe["Cluster"] = 0
            dataframe["Cluster_Distance"] = 0.0
            return dataframe, None, None

        reduced = self._reduce(matrix, len(dataframe))

        # Cap k near sqrt(n). Silhouette on a few dozen points happily rewards
        # over-splitting; this keeps the folder count sane as libraries grow.
        upper = min(
            MAX_CLUSTERS,
            len(dataframe) - 1,
            max(2, int(round(np.sqrt(len(dataframe))))),
        )

        if N_CLUSTERS is not None:
            candidates = [max(2, min(int(N_CLUSTERS), upper))]
        else:
            candidates = list(range(2, upper + 1))

        # A cluster smaller than this is almost always an outlier being split
        # off rather than a real group, and it drags the silhouette upward.
        min_cluster_size = max(2, int(0.05 * len(dataframe)))

        scores = []

        for k in candidates:
            model = KMeans(n_clusters=k, random_state=42, n_init=20)
            labels = model.fit_predict(reduced)

            if len(set(labels)) < 2:
                continue

            # Score the raw partition; merging afterwards would flatter the
            # silhouette and bias selection toward the smallest k.
            score = silhouette_score(reduced, labels)

            logger.info("k=%d silhouette=%.4f", k, score)
            scores.append((score, k, labels, model))

        # Silhouette differences under a few percent are noise. When that
        # happens, take the finer partition: the sqrt(n) cap already prevents
        # runaway splitting, and splitting a folder is cheaper for the user
        # than hunting for the tracks that should have been separated.
        best = None

        if scores:
            top = max(entry[0] for entry in scores)
            close = [entry for entry in scores if entry[0] >= 0.97 * top]
            best = max(close, key=lambda entry: entry[1])  # k break

        if best is None:
            dataframe["Cluster"] = 0
            dataframe["Cluster_Distance"] = 0.0
            logger.warning("Could not form more than one cluster.")
            return dataframe, reduced, None

        score, k, labels, model = best

        centroids = model.cluster_centers_
        distances = np.linalg.norm(reduced - centroids[labels], axis=1)

        counts = dict(zip(*np.unique(labels, return_counts=True)))
        dataframe["Cluster"] = labels
        dataframe["Cluster_Distance"] = distances
        dataframe["Cluster_Size"] = [counts[label] for label in labels]

        logger.info(
            "Clustering completed with %d clusters (silhouette %.4f).",
            len(counts),
            score,
        )

        # Undersized clusters are reported so the organizer can send their
        # members to Review. The partition itself is left intact: collapsing a
        # one-track cluster into its neighbour silently merges whole genres.
        if min(counts.values()) < min_cluster_size:
            logger.info(
                "Smallest cluster has %d files; those will be flagged for review.",
                min(counts.values()),
            )

        return dataframe, reduced, centroids


# ==========================================
# PART 4: FILE ORGANIZATION
# ==========================================

class AudioOrganizer:
    """Copy or move files into cluster/tempo folders, flagging outliers."""

    def __init__(self, output_dir, move_files=MOVE_FILES):
        self.output_dir = output_dir
        self.move_files = move_files

    @staticmethod
    def _already_sorted(destination, source):
        """True when the destination is the same file we would copy again.

        shutil.copy2 preserves mtime, so an equal size and timestamp means a
        previous run already placed this exact track here. Without this check,
        every rerun duplicates the whole library as _1, _2, _3...
        """
        try:
            destination_stat = destination.stat()
            source_stat = source.stat()
        except OSError:
            return False

        return (
            destination_stat.st_size == source_stat.st_size
            and int(destination_stat.st_mtime) == int(source_stat.st_mtime)
        )

    @staticmethod
    def _review_mask(dataframe):
        """Flag files that are far from their centroid or in a tiny cluster."""
        if "Cluster_Distance" not in dataframe.columns:
            return pd.Series(False, index=dataframe.index)

        distances = dataframe["Cluster_Distance"].to_numpy(dtype=float)
        flagged = np.zeros(len(dataframe), dtype=bool)

        if distances.size >= 4 and not np.allclose(distances, distances[0]):
            median = np.median(distances)
            mad = np.median(np.abs(distances - median))
            spread = np.std(distances) if mad <= 0 else 1.4826 * mad
            flagged |= distances > median + REVIEW_Z_SCORE * spread

        if "Cluster_Size" in dataframe.columns:
            sizes = dataframe["Cluster_Size"].to_numpy(dtype=float)
            min_size = max(2, int(0.05 * len(dataframe)))
            flagged |= sizes < min_size

        return pd.Series(flagged, index=dataframe.index)

    def organize_files(self, dataframe):
        """Route every file to its destination and record where it went."""
        review = self._review_mask(dataframe)
        destinations = []

        for row_index, row in dataframe.iterrows():
            source = Path(row["File_Path"])
            cluster = int(row["Cluster"])
            tempo_folder = categorize_tempo(row["BPM"])

            if bool(review.loc[row_index]):
                destination_folder = (
                    self.output_dir / "Review" / f"Cluster_{cluster}_{tempo_folder}"
                )
            else:
                destination_folder = (
                    self.output_dir / f"Cluster_{cluster}" / tempo_folder
                )

            destination_folder.mkdir(parents=True, exist_ok=True)
            destination = destination_folder / source.name
            counter = 1
            unchanged = False

            while destination.exists():
                if self._already_sorted(destination, source):
                    unchanged = True
                    break

                destination = destination_folder / (
                    f"{source.stem}_{counter}{source.suffix}"
                )
                counter += 1

            if unchanged:
                logger.info("Unchanged: %s -> %s", source.name, destination)
            elif self.move_files:
                shutil.move(str(source), str(destination))
            else:
                shutil.copy2(source, destination)

            destinations.append(str(destination))

            logger.info("Sorted %s -> %s", source.name, destination)

        dataframe["Destination"] = destinations
        dataframe["Needs_Review"] = review.to_numpy()

        return dataframe


# ==========================================
# PART 5: EVALUATION
# ==========================================

def evaluate_clusters(dataframe, matrix):
    """Report intrinsic and, when available, label-based cluster quality."""
    if "Cluster" not in dataframe.columns:
        print("\nNo cluster labels available to evaluate.")
        return None

    labels = dataframe["Cluster"]
    unique = labels.nunique()

    if matrix is None or unique < 2 or unique >= len(dataframe):
        print("\nNot enough clusters to calculate evaluation metrics.")
        return None

    results = {"Silhouette": silhouette_score(matrix, labels)}

    genres = dataframe["Original_Genre"]

    if genres.nunique() > 1:
        results["ARI"] = adjusted_rand_score(genres, labels)
        results["NMI"] = normalized_mutual_info_score(genres, labels)

    print("\n--- Clustering Evaluation ---")

    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    return results


# ==========================================
# PART 6: VISUALIZATION
# ==========================================

def create_correlation_chart(dataframe):
    """Save a correlation heatmap of the extracted numeric features."""
    excluded = {
        "File_Name", "File_Path", "Original_Genre", "Cluster",
        "Cluster_Distance", "Needs_Review", "Destination", "File_Size",
        "Modified_UTC", "Fingerprint",
    }

    feature_data = dataframe.drop(
        columns=[column for column in excluded if column in dataframe.columns],
        errors="ignore",
    ).select_dtypes(include=[np.number])

    if feature_data.shape[1] < 2:
        logger.warning("Not enough numeric features for a correlation chart.")
        return None

    correlation_matrix = feature_data.corr()

    size = float(np.clip(0.22 * feature_data.shape[1] + 6, 9.0, 16.0))

    plt.figure(figsize=(size, size * 0.85))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        annot=feature_data.shape[1] <= 25,
        fmt=".2f",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.7},
    )

    plt.title("Audio Feature Correlation Heatmap", fontsize=14)
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()

    chart_path = OUTPUT_DIR / "feature_correlation_heatmap.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Correlation chart saved to: {chart_path.resolve()}")

    return chart_path


def create_cluster_chart(dataframe, matrix):
    """Save a 2D PCA scatter of the clusters."""
    if matrix is None or "Cluster" not in dataframe.columns:
        return None

    if matrix.shape[1] < 2:
        return None

    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        matrix[:, 0],
        matrix[:, 1],
        c=dataframe["Cluster"],
        cmap="viridis",
        s=40,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.4,
    )

    plt.colorbar(scatter, label="Cluster")
    plt.xlabel("Principal component 1")
    plt.ylabel("Principal component 2")
    plt.title("Audio Similarity Clusters")
    plt.tight_layout()

    chart_path = OUTPUT_DIR / "cluster_scatter.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Cluster chart saved to: {chart_path.resolve()}")

    return chart_path


# ==========================================
# PART 7: MAIN PIPELINE
# ==========================================

def main():
    """Run the full pipeline exactly once."""
    logger.info("Starting Audio Similarity Sorter.")

    if not INPUT_DIR.exists():
        logger.error("Input directory does not exist: %s", INPUT_DIR.resolve())
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: features (single pass, cached)
    ingestion = AudioIngestion(INPUT_DIR)
    dataframe = ingestion.process_audio_files()

    if dataframe.empty:
        logger.warning("No valid audio files were processed.")
        return

    # Persist features so a re-run skips extraction.
    dataframe.drop(columns=["Destination", "Needs_Review"], errors="ignore").to_csv(
        CACHE_PATH, index=False
    )

    # Step 2: clustering
    clustering = AudioClustering()
    dataframe, matrix, _ = clustering.cluster_audio(dataframe)

    metrics = evaluate_clusters(dataframe, matrix)

    if "Cluster" not in dataframe.columns:
        logger.warning("Clustering could not be completed.")
        return

    # Step 3: organize files
    organizer = AudioOrganizer(OUTPUT_DIR)
    dataframe = organizer.organize_files(dataframe)

    # Step 4: metadata and summary
    dataframe.to_csv(OUTPUT_DIR / "audio_metadata.csv", index=False)

    if dataframe["Original_Genre"].nunique() > 1:
        summary = pd.crosstab(dataframe["Cluster"], dataframe["Original_Genre"])
        summary.to_csv(OUTPUT_DIR / "cluster_summary.csv")

    # Step 5: charts (built from the dataframe we already have)
    create_correlation_chart(dataframe)
    create_cluster_chart(dataframe, matrix)

    logger.info("=== AUDIO SORTING COMPLETE ===")
    logger.info("Processed files: %d", len(dataframe))
    logger.info("Clusters: %d", dataframe["Cluster"].nunique())

    if "Needs_Review" in dataframe.columns and dataframe["Needs_Review"].any():
        logger.info(
            "Flagged for review: %d", int(dataframe["Needs_Review"].sum())
        )

    if metrics:
        logger.info(
            "Silhouette: %.4f", metrics.get("Silhouette", float("nan"))
        )

    logger.info("Output directory: %s", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
