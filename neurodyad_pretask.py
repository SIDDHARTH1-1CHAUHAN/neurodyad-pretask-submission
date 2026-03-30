from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from cebra import CEBRA
from cebra.integrations.sklearn.metrics import goodness_of_fit_score
from mne.preprocessing import ICA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


RANDOM_SEED = 42
ICA_EXCLUDE_DEFAULT = {"Listener": [], "Speaker": []}


@dataclass
class PipelineConfig:
    base_dir: Path
    listener_path: Path
    speaker_path: Path
    outputs_dir: Path
    figures_dir: Path
    arrays_dir: Path
    metrics_dir: Path
    listener_exclude: list[int]
    speaker_exclude: list[int]
    random_seed: int = RANDOM_SEED
    cebra_output_dimension: int = 3
    cebra_batch_size: int = 512
    cebra_max_iterations: int = 1000
    cebra_learning_rate: float = 3e-4
    cebra_distance: str = "cosine"
    cebra_device: str = "cpu"
    cebra_num_gof_batches: int = 500
    knn_neighbors: int = 5
    test_size: float = 0.2


def build_config(
    base_dir: Path,
    listener_exclude: list[int] | None = None,
    speaker_exclude: list[int] | None = None,
) -> PipelineConfig:
    base_dir = Path(base_dir).resolve()
    outputs_dir = base_dir / "outputs"
    return PipelineConfig(
        base_dir=base_dir,
        listener_path=base_dir / "data" / "Neurodyad_Test" / "Listener.edf",
        speaker_path=base_dir / "data" / "Neurodyad_Test" / "Speaker.edf",
        outputs_dir=outputs_dir,
        figures_dir=outputs_dir / "figures",
        arrays_dir=outputs_dir / "arrays",
        metrics_dir=outputs_dir / "metrics",
        listener_exclude=list(ICA_EXCLUDE_DEFAULT["Listener"] if listener_exclude is None else listener_exclude),
        speaker_exclude=list(ICA_EXCLUDE_DEFAULT["Speaker"] if speaker_exclude is None else speaker_exclude),
    )


def ensure_output_dirs(config: PipelineConfig) -> None:
    for path in (config.outputs_dir, config.figures_dir, config.arrays_dir, config.metrics_dir):
        path.mkdir(parents=True, exist_ok=True)


def load_raw_pair(config: PipelineConfig) -> tuple[mne.io.BaseRaw, mne.io.BaseRaw]:
    listener_raw = mne.io.read_raw_edf(config.listener_path, preload=True, verbose="ERROR")
    speaker_raw = mne.io.read_raw_edf(config.speaker_path, preload=True, verbose="ERROR")
    return listener_raw, speaker_raw


def annotations_to_df(raw: mne.io.BaseRaw) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "index": np.arange(1, len(raw.annotations) + 1, dtype=int),
            "onset_s": raw.annotations.onset.astype(float),
            "duration_s": raw.annotations.duration.astype(float),
            "description": raw.annotations.description.astype(str),
        }
    )


def events_to_df(raw: mne.io.BaseRaw) -> tuple[pd.DataFrame, dict[str, int]]:
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    events_df = pd.DataFrame(events, columns=["sample", "previous", "event_id"])
    return events_df, event_id


def inspect_raw(raw: mne.io.BaseRaw, role: str) -> dict[str, Any]:
    annotations_df = annotations_to_df(raw)
    events_df, event_id = events_to_df(raw)
    print(f"\n[{role}]")
    print(f"n_channels: {len(raw.ch_names)}")
    print(f"sfreq: {raw.info['sfreq']}")
    print(f"duration_s: {raw.times[-1]:.3f}")
    print("channels:")
    print(raw.ch_names)
    print("\nannotations:")
    print(annotations_df.to_string(index=False))
    print("\nevent mapping:")
    print(event_id)
    print("\nevents:")
    if events_df.empty:
        print("(none)")
    else:
        print(events_df.to_string(index=False))
    return {
        "annotations_df": annotations_df,
        "events_df": events_df,
        "event_id": event_id,
        "channel_names": list(raw.ch_names),
        "duration_s": float(raw.times[-1]),
        "sfreq": float(raw.info["sfreq"]),
    }


def _normalize_channel_name(name: str) -> str:
    return "".join(ch for ch in name.upper() if ch.isalnum())


def resolve_reference_channel(ch_names: list[str]) -> str:
    normalized = {_normalize_channel_name(name): name for name in ch_names}
    for candidate in ("EEGVREF", "VREF", "EEGE65", "E65", "65"):
        if candidate in normalized:
            return normalized[candidate]
    for name in ch_names:
        upper_name = name.upper()
        if "VREF" in upper_name or upper_name.endswith("65"):
            return name
    raise RuntimeError("Could not resolve the reference channel to drop.")


def extract_din1_onsets(raw: mne.io.BaseRaw, role: str) -> list[float]:
    din1_times = [float(onset) for onset, desc in zip(raw.annotations.onset, raw.annotations.description) if str(desc) == "DIN1"]
    if len(din1_times) < 3:
        raise RuntimeError(f"{role} has only {len(din1_times)} DIN1 markers; at least 3 are required.")
    return din1_times[:3]


def compute_shared_windows(listener_raw: mne.io.BaseRaw, speaker_raw: mne.io.BaseRaw) -> tuple[dict[str, tuple[float, float]], pd.DataFrame]:
    listener_din1 = extract_din1_onsets(listener_raw, "Listener")
    speaker_din1 = extract_din1_onsets(speaker_raw, "Speaker")

    shared_windows = {
        "positive": (max(listener_din1[0], speaker_din1[0]), min(listener_din1[1], speaker_din1[1])),
        "negative": (max(listener_din1[2], speaker_din1[2]), min(float(listener_raw.times[-1]), float(speaker_raw.times[-1]))),
    }

    for affect_name, (start, stop) in shared_windows.items():
        if stop <= start:
            raise RuntimeError(f"Shared {affect_name} window is empty: start={start}, stop={stop}.")

    windows_df = pd.DataFrame(
        [
            {
                "affect": "positive",
                "listener_start_s": listener_din1[0],
                "listener_stop_s": listener_din1[1],
                "speaker_start_s": speaker_din1[0],
                "speaker_stop_s": speaker_din1[1],
                "shared_start_s": shared_windows["positive"][0],
                "shared_stop_s": shared_windows["positive"][1],
                "shared_duration_s": shared_windows["positive"][1] - shared_windows["positive"][0],
            },
            {
                "affect": "negative",
                "listener_start_s": listener_din1[2],
                "listener_stop_s": float(listener_raw.times[-1]),
                "speaker_start_s": speaker_din1[2],
                "speaker_stop_s": float(speaker_raw.times[-1]),
                "shared_start_s": shared_windows["negative"][0],
                "shared_stop_s": shared_windows["negative"][1],
                "shared_duration_s": shared_windows["negative"][1] - shared_windows["negative"][0],
            },
        ]
    )
    print("\nShared affect windows:")
    print(windows_df.to_string(index=False))
    return shared_windows, windows_df


def drop_reference_channel(raw: mne.io.BaseRaw, ref_channel: str) -> mne.io.BaseRaw:
    return raw.copy().drop_channels([ref_channel])


def fit_ica(raw_dropped: mne.io.BaseRaw, role: str, seed: int) -> tuple[mne.io.BaseRaw, ICA]:
    raw_for_ica = raw_dropped.copy().filter(l_freq=1.0, h_freq=40.0, verbose="ERROR")
    ica = ICA(n_components=0.99, method="fastica", random_state=seed, max_iter="auto")
    ica.fit(raw_for_ica, verbose="ERROR")
    print(f"\n[{role}] ICA fitted with {ica.n_components_} components.")
    return raw_for_ica, ica


def _excess_kurtosis(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=1, keepdims=True)
    centered = values - mean
    std = centered.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    normalized = centered / std
    return np.mean(normalized**4, axis=1) - 3.0


def summarize_ica_components(
    ica: ICA,
    raw_for_ica: mne.io.BaseRaw,
    role: str,
    figures_dir: Path,
    metrics_dir: Path,
) -> tuple[pd.DataFrame, Path]:
    sources = ica.get_sources(raw_for_ica)
    preview_stop = min(int(raw_for_ica.info["sfreq"] * 10), sources.n_times)
    preview = sources.get_data(start=0, stop=preview_stop)
    full_sources = sources.get_data()
    component_df = pd.DataFrame(
        {
            "component": np.arange(full_sources.shape[0], dtype=int),
            "variance": full_sources.var(axis=1),
            "std": full_sources.std(axis=1),
            "abs_kurtosis": np.abs(_excess_kurtosis(full_sources)),
        }
    ).sort_values(["abs_kurtosis", "variance"], ascending=[False, False], ignore_index=True)

    component_csv = metrics_dir / f"{role.lower()}_ica_component_stats.csv"
    component_df.to_csv(component_csv, index=False)

    n_plot = min(6, preview.shape[0])
    times = np.arange(preview.shape[1]) / raw_for_ica.info["sfreq"]
    fig, axes = plt.subplots(n_plot + 1, 1, figsize=(12, 2.0 * (n_plot + 1)), constrained_layout=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    for idx in range(n_plot):
        axes[idx].plot(times, preview[idx], linewidth=0.8)
        axes[idx].set_ylabel(f"IC {idx}")
    top_stats = component_df.head(12)
    axes[-1].bar(top_stats["component"].astype(str), top_stats["abs_kurtosis"])
    axes[-1].set_ylabel("|kurtosis|")
    axes[-1].set_xlabel("component")
    axes[-1].set_title(f"{role} ICA component summary")
    fig.suptitle(f"{role} ICA components: first 10 s traces and kurtosis ranking")
    figure_path = figures_dir / f"{role.lower()}_ica_component_summary.png"
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[{role}] ICA component summary saved to {figure_path}")
    print(component_df.head(10).to_string(index=False))
    return component_df, figure_path


def apply_ica(raw_segment: mne.io.BaseRaw, ica: ICA, exclude: list[int]) -> mne.io.BaseRaw:
    ica_to_apply = ica.copy()
    ica_to_apply.exclude = list(exclude)
    return ica_to_apply.apply(raw_segment.copy(), verbose="ERROR")


def save_psd_before_after(raw_before: mne.io.BaseRaw, raw_after: mne.io.BaseRaw, role: str, figures_dir: Path) -> Path:
    psd_before = raw_before.compute_psd(fmin=1.0, fmax=45.0, verbose="ERROR")
    psd_after = raw_after.compute_psd(fmin=1.0, fmax=45.0, verbose="ERROR")

    before_mean = psd_before.get_data().mean(axis=0)
    after_mean = psd_after.get_data().mean(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(psd_before.freqs, 10 * np.log10(before_mean), label="Before ICA", linewidth=1.5)
    ax.plot(psd_after.freqs, 10 * np.log10(after_mean), label="After ICA", linewidth=1.5)
    ax.set_title(f"{role} mean power spectrum before vs after ICA")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power/Frequency (dB/Hz)")
    ax.legend()
    ax.grid(alpha=0.3)
    figure_path = figures_dir / f"{role.lower()}_psd_before_after_ica.png"
    fig.savefig(figure_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return figure_path


def crop_shared_segment(raw_dropped: mne.io.BaseRaw, start_s: float, stop_s: float) -> mne.io.BaseRaw:
    return raw_dropped.copy().crop(tmin=start_s, tmax=stop_s, include_tmax=False)


def build_ica_applied_segments(
    raw_dropped: mne.io.BaseRaw,
    shared_windows: dict[str, tuple[float, float]],
    ica: ICA,
    exclude: list[int],
) -> dict[str, mne.io.BaseRaw]:
    segments: dict[str, mne.io.BaseRaw] = {}
    for affect_name, (start_s, stop_s) in shared_windows.items():
        segment = crop_shared_segment(raw_dropped, start_s, stop_s)
        segments[affect_name] = apply_ica(segment, ica, exclude)
    return segments


def build_clean_segments(
    raw_dropped: mne.io.BaseRaw,
    shared_windows: dict[str, tuple[float, float]],
    ica: ICA,
    exclude: list[int],
) -> dict[str, mne.io.BaseRaw]:
    return build_ica_applied_segments(raw_dropped, shared_windows, ica, exclude)


def build_joint_matrix(
    listener_segments: dict[str, mne.io.BaseRaw],
    speaker_segments: dict[str, mne.io.BaseRaw],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    blocks = []
    labels = []
    alignment_info = []
    label_map = {"positive": 0, "negative": 1}

    for affect_name in ("positive", "negative"):
        listener_data = listener_segments[affect_name].get_data()
        speaker_data = speaker_segments[affect_name].get_data()
        min_samples = min(listener_data.shape[1], speaker_data.shape[1])
        listener_trimmed = listener_data[:, :min_samples]
        speaker_trimmed = speaker_data[:, :min_samples]
        block = np.concatenate([listener_trimmed, speaker_trimmed], axis=0).T
        blocks.append(block)
        labels.append(np.full(min_samples, label_map[affect_name], dtype=int))
        alignment_info.append(
            {
                "affect": affect_name,
                "listener_samples_before_trim": int(listener_data.shape[1]),
                "speaker_samples_before_trim": int(speaker_data.shape[1]),
                "shared_samples_after_trim": int(min_samples),
                "trimmed_to_shared_minimum": bool(listener_data.shape[1] != speaker_data.shape[1]),
            }
        )

    X_raw = np.concatenate(blocks, axis=0).astype(np.float32)
    y = np.concatenate(labels, axis=0).astype(int)
    return X_raw, y, alignment_info


def zscore_channels(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = X.mean(axis=0, keepdims=True)
    stds = X.std(axis=0, keepdims=True)
    stds_safe = stds.copy()
    stds_safe[stds_safe == 0] = 1.0
    X_z = (X - means) / stds_safe
    return X_z.astype(np.float32), means.squeeze(0), stds_safe.squeeze(0)


def train_cebra_embedding(config: PipelineConfig, X: np.ndarray, labels: np.ndarray) -> tuple[CEBRA, np.ndarray]:
    model = CEBRA(
        model_architecture="offset1-model",
        output_dimension=config.cebra_output_dimension,
        max_iterations=config.cebra_max_iterations,
        batch_size=config.cebra_batch_size,
        learning_rate=config.cebra_learning_rate,
        distance=config.cebra_distance,
        device=config.cebra_device,
        verbose=False,
    )
    model.fit(X, labels)
    embedding = model.transform(X).astype(np.float32)
    return model, embedding


def evaluate_knn(config: PipelineConfig, embedding: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        embedding,
        labels,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=labels,
    )
    knn = KNeighborsClassifier(n_neighbors=config.knn_neighbors)
    knn.fit(X_train, y_train)
    predictions = knn.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return {
        "accuracy": float(accuracy),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_neighbors": int(config.knn_neighbors),
    }


def compute_gof(config: PipelineConfig, model: CEBRA, X: np.ndarray, labels: np.ndarray) -> tuple[float | None, str | None]:
    try:
        value = goodness_of_fit_score(model, X, labels, num_batches=config.cebra_num_gof_batches)
        return float(value), None
    except Exception as exc:  # pragma: no cover - defensive reporting for submission scripts
        return None, f"{type(exc).__name__}: {exc}"


def plot_embedding_3d(embedding: np.ndarray, labels: np.ndarray, title: str, output_path: Path) -> Path:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    colors = np.where(labels == 0, "#1f77b4", "#d62728")
    names = {0: "positive", 1: "negative"}
    for label_value in (0, 1):
        mask = labels == label_value
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            embedding[mask, 2],
            s=6,
            alpha=0.5,
            label=names[label_value],
            c=colors[mask],
        )
    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.set_zlabel("dim 3")
    ax.legend()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_cebra_loss(model: CEBRA, title: str, output_path: Path) -> Path:
    history = np.array(model.state_dict_["log"]["total"], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(history) + 1), history, linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("iteration")
    ax.set_ylabel("InfoNCE loss")
    ax.grid(alpha=0.3)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_arrays(config: PipelineConfig, X_raw: np.ndarray, X_z: np.ndarray, labels: np.ndarray, shuffled_labels: np.ndarray, embedding_main: np.ndarray, embedding_shuffled: np.ndarray) -> dict[str, str]:
    paths = {
        "X_raw_concat": config.arrays_dir / "X_raw_concat.npy",
        "X_zscore": config.arrays_dir / "X_zscore.npy",
        "labels": config.arrays_dir / "labels.npy",
        "labels_shuffled": config.arrays_dir / "labels_shuffled.npy",
        "embedding_main": config.arrays_dir / "embedding_main.npy",
        "embedding_shuffled": config.arrays_dir / "embedding_shuffled.npy",
    }
    np.save(paths["X_raw_concat"], X_raw)
    np.save(paths["X_zscore"], X_z)
    np.save(paths["labels"], labels)
    np.save(paths["labels_shuffled"], shuffled_labels)
    np.save(paths["embedding_main"], embedding_main)
    np.save(paths["embedding_shuffled"], embedding_shuffled)
    return {key: str(value) for key, value in paths.items()}


def load_saved_results(config: PipelineConfig) -> dict[str, Any]:
    metrics_json_path = config.metrics_dir / "metrics.json"
    with metrics_json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_psd_markdown(_: dict[str, Any]) -> str:
    return (
        "One thing to note is that the PSD barely changes here. That makes sense, because ICA was fitted "
        "separately for Listener and Speaker, but no components were excluded in the final executed run. "
        "So I see this plot more as a sanity check on the ICA step than as proof that the signals were cleaned."
    )


def build_part3_markdown(results: dict[str, Any]) -> str:
    main_acc = results["main_metrics"]["knn"]["accuracy"]
    control_acc = results["control_metrics"]["knn"]["accuracy"]
    main_gof = results["main_metrics"]["goodness_of_fit"]
    control_gof = results["control_metrics"]["goodness_of_fit"]
    main_gof_text = "not available" if main_gof is None else f"{main_gof:.6f}"
    control_gof_text = "not available" if control_gof is None else f"{control_gof:.6f}"
    return f"""### 3.1 Main embedding

In the main embedding, the positive and negative samples fall into two clearly separated clusters. Most of the points seem to sit in fairly dense groups, with a few edge points stretched farther out, but I do not see much real overlap between the two sides. My cautious read is that CEBRA picked up a consistent difference between the positive and negative listener-speaker EEG patterns in this dataset, although the perfect 5-NN score of **{main_acc:.4f}** and goodness-of-fit of **{main_gof_text}** still need to be interpreted carefully.

### 3.2 Shuffled control

In the shuffled control, that structure basically collapses. The two label groups sit on top of each other instead of forming clearly separated clusters, and the numbers move the same way: the 5-NN accuracy drops to **{control_acc:.4f}** and the goodness-of-fit is **{control_gof_text}**, which is essentially zero. That suggests CEBRA was learning something tied to the real labels in the original run, not just producing separation no matter how the labels were assigned.
"""


def build_reflection_markdown(results: dict[str, Any]) -> str:
    return """The strongest result in this run is the clear separation in the embedding, but the biggest limitation is still the way I evaluated it. I used a sample-wise train/test split, so temporally adjacent EEG samples can end up in both sets, and that can make a 1.0 KNN score look stronger than it really is. If I had more time and more data, I would repeat this with blocked or segment-level splits so the test set is made of truly separated time chunks, and I would also revisit the ICA step more carefully since I fitted it separately for Listener and Speaker but did not exclude any components in the final run.
"""


def build_submission_checklist_markdown(results: dict[str, Any]) -> str:
    return f"""- EDF files loaded successfully from the provided directory.
- DIN1 annotations were printed before cropping, along with MNE event mappings.
- Reference channel handling was documented and applied as `{results['reference_channel']}`.
- Listener and Speaker were aligned using shared-overlap positive and negative windows.
- A `T x 128` matrix was built, z-normalized per channel, and saved.
- Main and shuffled-label 3D CEBRA embeddings were trained and saved.
- KNN accuracy and goodness-of-fit were reported in `metrics.json`.
- ICA status was documented: {results['artifact_status']}
"""


def _centroid_distance(embedding: np.ndarray, labels: np.ndarray) -> float:
    positive_mean = embedding[labels == 0].mean(axis=0)
    negative_mean = embedding[labels == 1].mean(axis=0)
    return float(np.linalg.norm(positive_mean - negative_mean))


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    ensure_output_dirs(config)
    listener_raw, speaker_raw = load_raw_pair(config)

    listener_inspection = inspect_raw(listener_raw, "Listener")
    speaker_inspection = inspect_raw(speaker_raw, "Speaker")

    reference_channel_listener = resolve_reference_channel(listener_raw.ch_names)
    reference_channel_speaker = resolve_reference_channel(speaker_raw.ch_names)
    if reference_channel_listener != reference_channel_speaker:
        raise RuntimeError(
            f"Reference channel mismatch between Listener ({reference_channel_listener}) and Speaker ({reference_channel_speaker})."
        )
    reference_channel = reference_channel_listener
    print(f"\nReference channel to drop: {reference_channel}")

    shared_windows, windows_df = compute_shared_windows(listener_raw, speaker_raw)

    listener_dropped = drop_reference_channel(listener_raw, reference_channel)
    speaker_dropped = drop_reference_channel(speaker_raw, reference_channel)
    print(f"Dropped {reference_channel}. Listener channels now: {len(listener_dropped.ch_names)}")
    print(f"Dropped {reference_channel}. Speaker channels now: {len(speaker_dropped.ch_names)}")

    listener_for_ica, listener_ica = fit_ica(listener_dropped, "Listener", config.random_seed)
    speaker_for_ica, speaker_ica = fit_ica(speaker_dropped, "Speaker", config.random_seed)

    listener_component_df, listener_ica_figure = summarize_ica_components(
        listener_ica, listener_for_ica, "Listener", config.figures_dir, config.metrics_dir
    )
    speaker_component_df, speaker_ica_figure = summarize_ica_components(
        speaker_ica, speaker_for_ica, "Speaker", config.figures_dir, config.metrics_dir
    )

    listener_clean_full = apply_ica(listener_dropped, listener_ica, config.listener_exclude)
    speaker_clean_full = apply_ica(speaker_dropped, speaker_ica, config.speaker_exclude)

    psd_figure = save_psd_before_after(listener_dropped, listener_clean_full, "Listener", config.figures_dir)

    listener_segments = build_ica_applied_segments(listener_dropped, shared_windows, listener_ica, config.listener_exclude)
    speaker_segments = build_ica_applied_segments(speaker_dropped, shared_windows, speaker_ica, config.speaker_exclude)

    X_raw, labels, alignment_info = build_joint_matrix(listener_segments, speaker_segments)
    X_z, means, stds = zscore_channels(X_raw)

    main_model, embedding_main = train_cebra_embedding(config, X_z, labels)
    main_knn = evaluate_knn(config, embedding_main, labels)
    main_gof, main_gof_error = compute_gof(config, main_model, X_z, labels)

    rng = np.random.default_rng(config.random_seed)
    shuffled_labels = rng.permutation(labels)
    control_model, embedding_shuffled = train_cebra_embedding(config, X_z, shuffled_labels)
    control_knn = evaluate_knn(config, embedding_shuffled, shuffled_labels)
    control_gof, control_gof_error = compute_gof(config, control_model, X_z, shuffled_labels)

    array_paths = save_arrays(config, X_raw, X_z, labels, shuffled_labels, embedding_main, embedding_shuffled)
    main_embedding_figure = plot_embedding_3d(
        embedding_main,
        labels,
        "CEBRA embedding (main labels)",
        config.figures_dir / "embedding_main_3d.png",
    )
    shuffled_embedding_figure = plot_embedding_3d(
        embedding_shuffled,
        shuffled_labels,
        "CEBRA embedding (shuffled labels)",
        config.figures_dir / "embedding_shuffled_3d.png",
    )
    main_loss_figure = plot_cebra_loss(main_model, "CEBRA loss history (main labels)", config.figures_dir / "cebra_loss_main.png")
    shuffled_loss_figure = plot_cebra_loss(
        control_model, "CEBRA loss history (shuffled labels)", config.figures_dir / "cebra_loss_shuffled.png"
    )

    if config.listener_exclude or config.speaker_exclude:
        artifact_status = (
            "ICA was fitted separately for Listener and Speaker. "
            f"Excluded components used for this run: Listener={config.listener_exclude}, Speaker={config.speaker_exclude}."
        )
    else:
        artifact_status = (
            "ICA was fitted separately for Listener and Speaker. "
            "No ICA components were excluded in the final executed run."
        )

    results = {
        "base_dir": str(config.base_dir),
        "listener_path": str(config.listener_path),
        "speaker_path": str(config.speaker_path),
        "reference_channel": reference_channel,
        "shared_windows_seconds": windows_df.to_dict(orient="records"),
        "alignment_info": alignment_info,
        "artifact_status": artifact_status,
        "listener_inspection": {
            "duration_s": listener_inspection["duration_s"],
            "sfreq": listener_inspection["sfreq"],
            "n_channels_original": len(listener_inspection["channel_names"]),
            "annotation_count": int(len(listener_inspection["annotations_df"])),
            "event_id": listener_inspection["event_id"],
        },
        "speaker_inspection": {
            "duration_s": speaker_inspection["duration_s"],
            "sfreq": speaker_inspection["sfreq"],
            "n_channels_original": len(speaker_inspection["channel_names"]),
            "annotation_count": int(len(speaker_inspection["annotations_df"])),
            "event_id": speaker_inspection["event_id"],
        },
        "main_metrics": {
            "knn": main_knn,
            "goodness_of_fit": main_gof,
            "goodness_of_fit_error": main_gof_error,
            "class_centroid_distance": _centroid_distance(embedding_main, labels),
        },
        "control_metrics": {
            "knn": control_knn,
            "goodness_of_fit": control_gof,
            "goodness_of_fit_error": control_gof_error,
            "class_centroid_distance": _centroid_distance(embedding_shuffled, shuffled_labels),
        },
        "matrix_shape": list(X_raw.shape),
        "zscore_shape": list(X_z.shape),
        "label_counts": {"positive": int(np.sum(labels == 0)), "negative": int(np.sum(labels == 1))},
        "arrays": array_paths,
        "figures": {
            "listener_ica_component_summary": str(listener_ica_figure),
            "speaker_ica_component_summary": str(speaker_ica_figure),
            "listener_psd_before_after": str(psd_figure),
            "embedding_main_3d": str(main_embedding_figure),
            "embedding_shuffled_3d": str(shuffled_embedding_figure),
            "cebra_loss_main": str(main_loss_figure),
            "cebra_loss_shuffled": str(shuffled_loss_figure),
        },
        "ica_component_tables": {
            "listener_top_components": listener_component_df.head(10).to_dict(orient="records"),
            "speaker_top_components": speaker_component_df.head(10).to_dict(orient="records"),
        },
        "normalization_summary": {
            "mean_abs_after_zscore": float(np.mean(np.abs(X_z.mean(axis=0)))),
            "std_mean_after_zscore": float(np.mean(X_z.std(axis=0))),
            "channel_means_shape": int(means.shape[0]),
            "channel_stds_shape": int(stds.shape[0]),
        },
        "cebra_config": {
            "output_dimension": config.cebra_output_dimension,
            "batch_size": config.cebra_batch_size,
            "max_iterations": config.cebra_max_iterations,
            "learning_rate": config.cebra_learning_rate,
            "distance": config.cebra_distance,
            "device": config.cebra_device,
        },
    }

    metrics_json_path = config.metrics_dir / "metrics.json"
    with metrics_json_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    metrics_text_path = config.metrics_dir / "summary.txt"
    metrics_text_path.write_text(
        "\n".join(
            [
                f"Reference channel dropped: {reference_channel}",
                f"Matrix shape: {tuple(X_raw.shape)}",
                f"Main KNN accuracy: {main_knn['accuracy']:.6f}",
                f"Main goodness-of-fit: {main_gof if main_gof is not None else 'not available'}",
                f"Shuffled KNN accuracy: {control_knn['accuracy']:.6f}",
                f"Shuffled goodness-of-fit: {control_gof if control_gof is not None else 'not available'}",
                artifact_status,
            ]
        ),
        encoding="utf-8",
    )
    print(f"\nSaved metrics to {metrics_json_path}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroDyads ML4SCI GSoC 2026 pre-task pipeline.")
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--listener-exclude", type=int, nargs="*", default=None)
    parser.add_argument("--speaker-exclude", type=int, nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(
        base_dir=args.base_dir,
        listener_exclude=args.listener_exclude,
        speaker_exclude=args.speaker_exclude,
    )
    results = run_pipeline(config)
    print("\nRun complete.")
    print(json.dumps(
        {
            "main_knn_accuracy": results["main_metrics"]["knn"]["accuracy"],
            "main_goodness_of_fit": results["main_metrics"]["goodness_of_fit"],
            "shuffled_knn_accuracy": results["control_metrics"]["knn"]["accuracy"],
            "shuffled_goodness_of_fit": results["control_metrics"]["goodness_of_fit"],
            "artifact_status": results["artifact_status"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
