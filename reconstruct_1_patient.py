#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 00:20:04 2026

@author: noe
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

DATA_DIR = r'/Users/noe/Desktop/Patient Data'
pid = '194008'

# ------------------
# load data
# ------------------
with open(os.path.join(DATA_DIR, f'Patient_{pid}_info.json'), 'r') as f:
    info = json.load(f)

epoch_size = info['epochSize']

fs, rec = wavfile.read(os.path.join(DATA_DIR, f'Patient_{pid}_rec.wav'))

n_epochs = len(rec) // epoch_size
rec_epochs = rec.reshape(n_epochs, epoch_size)

print("rec_epochs shape:", rec_epochs.shape)

# ------------------
# split A/B/C/D by position
# ------------------
A = rec_epochs[0::4]
B = rec_epochs[1::4]
C = rec_epochs[2::4]
D = rec_epochs[3::4]

print("A shape:", A.shape)
print("B shape:", B.shape)
print("C shape:", C.shape)
print("D shape:", D.shape)

# ------------------
# nonlinear combination per group of 4
# ------------------
teoae_epochs = (A + B + C - D) / 6.0

print("teoae_epochs shape:", teoae_epochs.shape)

# ------------------
# average across all reconstructed epochs
# ------------------
teoae_mean = np.mean(teoae_epochs, axis=0)

# time axis in ms
t_ms = np.arange(epoch_size) / fs * 1000

# ------------------
# plots
# ------------------
plt.figure(figsize=(10,4))
plt.plot(t_ms, teoae_mean)
plt.title(f'Patient {pid} - reconstructed TEOAE (mean)')
plt.xlabel('Time (ms)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.show()

# compare raw averages of A/B/C/D
plt.figure(figsize=(10,5))
plt.plot(t_ms, np.mean(A, axis=0), label='A', alpha=0.8)
plt.plot(t_ms, np.mean(B, axis=0), label='B', alpha=0.8)
plt.plot(t_ms, np.mean(C, axis=0), label='C', alpha=0.8)
plt.plot(t_ms, np.mean(D, axis=0), label='D', alpha=0.8)
plt.title(f'Patient {pid} - mean raw epochs by trigger')
plt.xlabel('Time (ms)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.show()

# show first few reconstructed epochs
plt.figure(figsize=(10,5))
for i in range(10):
    plt.plot(t_ms, teoae_epochs[i], alpha=0.5)
plt.title(f'Patient {pid} - first 10 reconstructed epochs')
plt.xlabel('Time (ms)')
plt.ylabel('Amplitude')
plt.grid(True)
plt.show()