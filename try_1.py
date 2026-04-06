#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 00:17:54 2026

@author: noe
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

DATA_DIR = r'/Users/noe/Desktop/Patient Data'
pid = '194008'

def load_wav(path):
    fs, x = wavfile.read(path)
    return fs, x

with open(os.path.join(DATA_DIR, f'Patient_{pid}_info.json'), 'r') as f:
    info = json.load(f)

epoch_size = info['epochSize']

names = ['rec', 'triggerA', 'triggerB', 'triggerC', 'triggerD',
         'activeA', 'activeB', 'activeC', 'activeD']

signals = {}
for name in names:
    fs, x = load_wav(os.path.join(DATA_DIR, f'Patient_{pid}_{name}.wav'))
    signals[name] = x

n_epochs = len(signals['rec']) // epoch_size
print("n_epochs =", n_epochs)

# reshape
epochs = {}
for name, x in signals.items():
    epochs[name] = x.reshape(n_epochs, epoch_size)

print("rec epochs shape:", epochs['rec'].shape)
print("triggerA epochs shape:", epochs['triggerA'].shape)

for name in ['triggerA', 'triggerB', 'triggerC', 'triggerD',
             'activeA', 'activeB', 'activeC', 'activeD']:
    x = epochs[name]
    per_epoch_sum = np.sum(x > 0, axis=1)
    print(f"\n{name}")
    print("first 20 epoch sums:", per_epoch_sum[:20])
    print("unique sums:", np.unique(per_epoch_sum)[:20])
    
    trigger_labels = []

for i in range(n_epochs):
    present = []
    for lab in ['A', 'B', 'C', 'D']:
        if np.any(epochs[f'trigger{lab}'][i] > 0):
            present.append(lab)
    trigger_labels.append(present)

print("\nFirst 30 epoch labels:")
for i in range(30):
    print(i, trigger_labels[i])