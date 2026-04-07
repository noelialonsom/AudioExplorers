#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OAE pipeline:
1. Group patient files from flat folder structure
2. Reconstruct TEOAE
3. Show plots in Spyder
4. Compute SNR ranking
5. Classify PASS / REFER
6. Load lost OAE templates
7. Match templates to PASS patients
"""

import os
import re
import json
import warnings
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning
from scipy.optimize import linear_sum_assignment


# =========================
# CONFIG
# =========================
DATA_DIR = "/Users/noe/Documents/GitHub/AudioExplorers/Patient Data"
N_PASS = 8

SIGNAL_WINDOW_MS = (2, 10)
NOISE_WINDOW_MS = (12, 20)
MATCH_WINDOW_MS = (2, 12)


# =========================
# BASIC HELPERS
# =========================
def load_wav(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        fs, x = wavfile.read(path)

    x = np.asarray(x, dtype=np.float64)

    if x.ndim > 1:
        x = np.mean(x, axis=1)

    return fs, x


def load_info(path):
    with open(path, "r") as f:
        return json.load(f)


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sqrt(np.mean(x ** 2))


def normalize_signal(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


def ms_to_samples(fs, start_ms, end_ms):
    i0 = int(start_ms * fs / 1000)
    i1 = int(end_ms * fs / 1000)
    return i0, i1


# =========================
# FILE GROUPING
# =========================
def group_patient_files(data_dir):
    patient_files = {}

    for fname in os.listdir(data_dir):
        fpath = os.path.join(data_dir, fname)

        if not os.path.isfile(fpath):
            continue

        if fname.startswith("."):
            continue

        m_wav = re.match(r"Patient_(\d+)_(rec|trigger[ABCD]|active[ABCD])\.wav$", fname)
        if m_wav:
            pid = m_wav.group(1)
            key = m_wav.group(2)

            if pid not in patient_files:
                patient_files[pid] = {}

            patient_files[pid][key] = fpath
            continue

        m_json = re.match(r"Patient_(\d+)_info\.json$", fname)
        if m_json:
            pid = m_json.group(1)

            if pid not in patient_files:
                patient_files[pid] = {}

            patient_files[pid]["info"] = fpath

    return dict(sorted(patient_files.items()))


# =========================
# RECONSTRUCTION
# =========================
def reconstruct_patient(files_dict):
    fs, rec = load_wav(files_dict["rec"])
    info = load_info(files_dict["info"])

    epoch_size = info.get("epoch_size", 882)

    n_epochs = len(rec) // epoch_size
    rec = rec[:n_epochs * epoch_size]
    rec_epochs = rec.reshape(n_epochs, epoch_size)

    A = rec_epochs[0::4]
    B = rec_epochs[1::4]
    C = rec_epochs[2::4]
    D = rec_epochs[3::4]

    m = min(len(A), len(B), len(C), len(D))
    A, B, C, D = A[:m], B[:m], C[:m], D[:m]

    teoae_epochs = (A + B + C - D) / 6.0
    mean_teoae = np.mean(teoae_epochs, axis=0)

    return {
        "fs": fs,
        "epoch_size": epoch_size,
        "n_epochs": n_epochs,
        "teoae_epochs": teoae_epochs,
        "mean_teoae": mean_teoae,
        "info": info,
    }


# =========================
# PLOTTING
# =========================
def plot_patient(patient_id, signal, fs):
    t_ms = np.arange(len(signal)) / fs * 1000

    s0, s1 = SIGNAL_WINDOW_MS
    n0, n1 = NOISE_WINDOW_MS

    plt.figure(figsize=(10, 4))
    plt.plot(t_ms, signal, label="Mean TEOAE")
    plt.axvspan(s0, s1, alpha=0.2, label="Signal window")
    plt.axvspan(n0, n1, alpha=0.2, label="Noise window")
    plt.title(f"Patient {patient_id}")
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show(block=False)


def plot_selected_patients(all_results, patient_ids):
    for pid in patient_ids:
        plot_patient(pid, all_results[pid]["mean_teoae"], all_results[pid]["fs"])


# =========================
# SNR / CLASSIFICATION
# =========================
def compute_snr(signal, fs):
    s0, s1 = ms_to_samples(fs, *SIGNAL_WINDOW_MS)
    n0, n1 = ms_to_samples(fs, *NOISE_WINDOW_MS)

    signal_part = signal[s0:s1]
    noise_part = signal[n0:n1]

    snr_db = 20 * np.log10(rms(signal_part) / (rms(noise_part) + 1e-12))
    return snr_db


def classify_patients(summary, n_pass=N_PASS):
    summary = sorted(summary, key=lambda x: x[1], reverse=True)
    pass_patients = [pid for pid, _ in summary[:n_pass]]
    refer_patients = [pid for pid, _ in summary[n_pass:]]
    return pass_patients, refer_patients


# =========================
# TEMPLATE LOADING
# =========================
def _extract_templates_from_json(data):
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["lostOaes", "templates", "oaes", "signals"]:
            if key in data:
                return data[key]

        # fallback: if dict values look like templates
        return list(data.values())

    raise ValueError("Unsupported JSON structure for lostOaes.json")


def _coerce_template_array(template):
    """
    Convert one template into a 1D float array if possible.
    Handles plain lists and dict-like containers.
    """
    if isinstance(template, dict):
        for key in ["signal", "waveform", "data", "values", "samples"]:
            if key in template:
                template = template[key]
                break

    arr = np.asarray(template, dtype=np.float64)

    if arr.ndim == 0:
        raise ValueError(f"Template is scalar instead of 1D array: {template}")

    arr = arr.ravel()
    return arr


def load_templates(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    raw_templates = _extract_templates_from_json(data)

    templates = []
    for i, t in enumerate(raw_templates):
        arr = _coerce_template_array(t)
        templates.append(arr)

    return templates


def inspect_templates(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    print("\n=== TEMPLATE JSON INSPECTION ===")
    print("Top-level type:", type(data))

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

    extracted = _extract_templates_from_json(data)
    print("Number of extracted templates:", len(extracted))

    first = extracted[0]
    print("First template type:", type(first))

    if isinstance(first, dict):
        print("First template keys:", list(first.keys()))

    try:
        arr = _coerce_template_array(first)
        print("First template shape after conversion:", arr.shape)
    except Exception as e:
        print("First template conversion error:", e)


# =========================
# MATCHING
# =========================
def similarity_score(a, b, fs):
    i0, i1 = ms_to_samples(fs, *MATCH_WINDOW_MS)

    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()

    m = min(len(a), len(b))
    a = a[:m]
    b = b[:m]

    a = a[i0:i1]
    b = b[i0:i1]

    a = normalize_signal(a)
    b = normalize_signal(b)

    return float(np.dot(a, b) / len(a))


def build_similarity_matrix(templates, pass_patients, all_results):
    n_templates = len(templates)
    n_patients = len(pass_patients)

    sim = np.zeros((n_templates, n_patients), dtype=np.float64)

    for i, template in enumerate(templates):
        for j, pid in enumerate(pass_patients):
            patient_signal = all_results[pid]["mean_teoae"]
            fs = all_results[pid]["fs"]
            sim[i, j] = similarity_score(template, patient_signal, fs)

    return sim


def match_templates_to_patients(sim_matrix, pass_patients):
    cost = -sim_matrix
    row_ind, col_ind = linear_sum_assignment(cost)

    matches = []
    for r, c in zip(row_ind, col_ind):
        matches.append({
            "template_index": int(r),
            "patient_id": pass_patients[c],
            "score": float(sim_matrix[r, c]),
        })

    matches = sorted(matches, key=lambda x: x["template_index"])
    return matches


# =========================
# PRINT HELPERS
# =========================
def print_snr_table(summary):
    print("\n=== SNR RANKING ===")
    for pid, snr in summary:
        print(f"Patient {pid}: SNR = {snr:.2f} dB")


def print_pass_refer(summary, pass_patients):
    print("\n=== PASS / REFER ===")
    for pid, snr in summary:
        label = "PASS" if pid in pass_patients else "REFER"
        print(f"Patient {pid}: SNR = {snr:.2f} dB -> {label}")


def print_similarity_matrix(sim_matrix, pass_patients):
    print("\n=== SIMILARITY MATRIX ===")
    print("Rows = templates")
    print("Cols = pass patients")
    print("Pass patients order:", pass_patients)
    print(np.round(sim_matrix, 3))


def print_matches(matches):
    print("\n=== TEMPLATE MATCHES ===")
    for m in matches:
        print(
            f"Template {m['template_index']} -> Patient {m['patient_id']} "
            f"| similarity = {m['score']:.4f}"
        )


def print_final_results_table(summary, pass_patients):
    print("\n=== FINAL RESULTS TABLE ===")
    print("Patient ID | SNR (dB) | Decision")
    for pid, snr in summary:
        label = "PASS" if pid in pass_patients else "REFER"
        print(f"{pid} | {snr:.2f} | {label}")


# =========================
# MAIN
# =========================
def main(show_all_plots=False):
    print("DATA_DIR exists?", os.path.exists(DATA_DIR))
    print("DATA_DIR =", DATA_DIR)

    patient_files = group_patient_files(DATA_DIR)

    print(f"\nFound {len(patient_files)} patients\n")
    for pid, files in patient_files.items():
        print(f"Patient {pid}: {sorted(files.keys())}")

    all_results = {}

    # Reconstruction
    for pid, files in patient_files.items():
        needed = ["rec", "info"]
        missing = [k for k in needed if k not in files]
        if missing:
            print(f"\nSkipping patient {pid}, missing: {missing}")
            continue

        print(f"\nProcessing patient {pid}...")
        result = reconstruct_patient(files)
        all_results[pid] = result

        print(
            f"  fs={result['fs']} | epoch_size={result['epoch_size']} | "
            f"n_epochs={result['n_epochs']} | teoae_epochs={result['teoae_epochs'].shape}"
        )

        if show_all_plots:
            plot_patient(pid, result["mean_teoae"], result["fs"])

    print("\nReconstruction done.")

    # SNR
    summary = []
    for pid, result in all_results.items():
        snr = compute_snr(result["mean_teoae"], result["fs"])
        summary.append((pid, snr))

    summary = sorted(summary, key=lambda x: x[1], reverse=True)
    print_snr_table(summary)

    # PASS / REFER
    pass_patients, refer_patients = classify_patients(summary, n_pass=N_PASS)
    print_pass_refer(summary, pass_patients)

    # Show only a few useful plots by default
    # strong PASS, weak PASS, REFER
    selected_to_plot = [summary[0][0], summary[N_PASS - 1][0], summary[-1][0]]
    print("\nShowing example plots for:", selected_to_plot)
    plot_selected_patients(all_results, selected_to_plot)

    # Templates
    templates_path = os.path.join(DATA_DIR, "lostOaes.json")
    inspect_templates(templates_path)
    templates = load_templates(templates_path)
    print(f"\nLoaded {len(templates)} templates from lostOaes.json")

    # Matching
    sim_matrix = build_similarity_matrix(templates, pass_patients, all_results)
    print_similarity_matrix(sim_matrix, pass_patients)

    matches = match_templates_to_patients(sim_matrix, pass_patients)
    print_matches(matches)

    print_final_results_table(summary, pass_patients)

    return all_results, summary, pass_patients, refer_patients, templates, sim_matrix, matches


if __name__ == "__main__":
    all_results, summary, pass_patients, refer_patients, templates, sim_matrix, matches = main(show_all_plots=False)