#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 00:00:13 2026

@author: noe
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

DATA_DIR = r'/Users/noe/Desktop/Patient Data'
pid = '194008'

def load_wav(name):
    path = os.path.join(DATA_DIR, name)
    fs, x = wavfile.read(path)
    return fs, x

# files
wav_names = [
    f'Patient_{pid}_rec.wav',
    f'Patient_{pid}_triggerA.wav',
    f'Patient_{pid}_triggerB.wav',
    f'Patient_{pid}_triggerC.wav',
    f'Patient_{pid}_triggerD.wav',
    f'Patient_{pid}_activeA.wav',
    f'Patient_{pid}_activeB.wav',
    f'Patient_{pid}_activeC.wav',
    f'Patient_{pid}_activeD.wav',
]

# load info
with open(os.path.join(DATA_DIR, f'Patient_{pid}_info.json'), 'r') as f:
    info = json.load(f)

epoch_size = info['epochSize']
print("INFO:", info)
print("epoch_size:", epoch_size)

signals = {}
for name in wav_names:
    fs, x = load_wav(name)
    signals[name] = x
    print(f'{name}: shape={x.shape}, dtype={x.dtype}, min={np.min(x):.3f}, max={np.max(x):.3f}, unique sample maybe?')

# check number of epochs
rec = signals[f'Patient_{pid}_rec.wav']
n_epochs = len(rec) // epoch_size
print("\nTotal samples:", len(rec))
print("Epochs:", n_epochs)
print("Remainder:", len(rec) % epoch_size)

# inspect first few epochs in rec
plt.figure(figsize=(12,4))
plt.plot(rec[:5*epoch_size])
plt.title('rec.wav - first 5 epochs')
plt.grid(True)
plt.show()

# inspect trigger files first 5 epochs
for label in ['A', 'B', 'C', 'D']:
    x = signals[f'Patient_{pid}_trigger{label}.wav']
    plt.figure(figsize=(12,3))
    plt.plot(x[:5*epoch_size])
    plt.title(f'trigger{label} - first 5 epochs')
    plt.grid(True)
    plt.show()

# inspect active files first 5 epochs
for label in ['A', 'B', 'C', 'D']:
    x = signals[f'Patient_{pid}_active{label}.wav']
    plt.figure(figsize=(12,3))
    plt.plot(x[:5*epoch_size])
    plt.title(f'active{label} - first 5 epochs')
    plt.grid(True)
    plt.show()

# reshape into epochs
rec_epochs = rec[:n_epochs*epoch_size].reshape(n_epochs, epoch_size)
print("\nrec_epochs shape:", rec_epochs.shape)

# average raw epoch just to see general shape
mean_epoch = np.mean(rec_epochs, axis=0)

plt.figure(figsize=(10,4))
plt.plot(mean_epoch)
plt.title('Average raw epoch')
plt.grid(True)
plt.show()