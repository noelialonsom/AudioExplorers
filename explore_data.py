#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 23:41:28 2026

@author: noe
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

DATA_DIR = r'/Users/noe/Desktop/Patient Data'

files = os.listdir(DATA_DIR)
print(f"Found {len(files)} files")

# show first 20 files
for f in files[:20]:
    print(f)

# collect patient ids
patient_ids = set()

for f in files:
    if f.startswith("Patient_"):
        parts = f.split("_")
        if len(parts) >= 2:
            patient_ids.add(parts[1])

patient_ids = sorted(patient_ids)
print("\nPatients found:")
print(patient_ids)
print(f"Total patients: {len(patient_ids)}")

# pick first patient
pid = patient_ids[0]
print(f"\nTesting patient: {pid}")

# build file paths
rec_path = os.path.join(DATA_DIR, f"Patient_{pid}_rec.wav")
info_path = os.path.join(DATA_DIR, f"Patient_{pid}_info.json")

# load audio
fs, rec = wavfile.read(rec_path)
print("\nrec.wav loaded")
print("Sampling rate:", fs)
print("Shape:", rec.shape)
print("Dtype:", rec.dtype)

# load json
with open(info_path, "r") as f:
    info = json.load(f)

print("\ninfo.json contents:")
print(info)

# plot first part of the recording
plt.figure(figsize=(12, 4))
plt.plot(rec[:5000])
plt.title(f"Patient {pid} - first 5000 samples")
plt.xlabel("Sample")
plt.ylabel("Amplitude")
plt.grid(True)
plt.show()