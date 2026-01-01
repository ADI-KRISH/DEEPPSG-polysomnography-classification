import os
import numpy as np
import torch
from torch.utils.data import Dataset
import mne
import xml.etree.ElementTree as ET
from scipy import signal
from PIL import Image
from scipy.signal import butter, filtfilt
# Helper Functions
def generate_spectrogram(data_segment, fs=100, img_size=224):
    """Converts a 1D signal into a 2D Spectrogram Image"""
    f, t, Sxx = signal.spectrogram(data_segment, fs, nperseg=128, noverlap=64)
    Sxx = np.log(Sxx + 1e-6)
    Sxx = (Sxx - Sxx.min()) / (Sxx.max() - Sxx.min() + 1e-6)
    img = Image.fromarray((Sxx * 255).astype(np.uint8))
    img = img.resize((img_size, img_size), resample=Image.BILINEAR)
    img_tensor = torch.tensor(np.array(img), dtype=torch.float32) / 255.0
    return img_tensor

def stack_eeg_channels(eeg1, eeg2, eeg3, fs=100):
    """Stacks 3 EEG spectrograms into an RGB-like image"""
    spec1 = generate_spectrogram(eeg1, fs)
    spec2 = generate_spectrogram(eeg2, fs)
    spec3 = generate_spectrogram(eeg3, fs)
    return torch.stack([spec1, spec2, spec3], dim=0)

def parse_mesa_xml_labels(xml_path, epoch_len=30):
    """Parses MESA XML to get the ground truth sleep stages"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    events = []
    for event in root.findall(".//ScoredEvent"):
        if event.find("EventType").text != "Stages|Stages":
            continue
        concept = event.find("EventConcept").text
        start = float(event.find("Start").text)
        duration = float(event.find("Duration").text)
        label = -1
        if "Wake" in concept or "|0" in concept: label = 0
        elif "Stage 1" in concept or "|1" in concept: label = 1
        elif "Stage 2" in concept or "|2" in concept: label = 2
        elif "Stage 3" in concept or "|3" in concept: label = 3
        elif "Stage 4" in concept or "|4" in concept: label = 3
        elif "REM" in concept or "|5" in concept: label = 4
        if label != -1:
            events.append((start, duration, label))
    events.sort(key=lambda x: x[0])
    if not events: return []
    total_duration = events[-1][0] + events[-1][1]
    num_epochs = int(total_duration // epoch_len)
    dense_labels = np.zeros(num_epochs, dtype=int)
    for start, duration, label in events:
        start_epoch = int(start // epoch_len)
        end_epoch = int((start + duration) // epoch_len)
        start_epoch = max(0, start_epoch)
        end_epoch = min(num_epochs, end_epoch)
        dense_labels[start_epoch:end_epoch] = label
    return dense_labels

# Dataset Class
class MesaLazyDataset(Dataset):
    def __init__(self, records_list, history_len=5, target_fs=100):
        self.records = records_list
        self.history_len = history_len
        self.target_fs = target_fs
        
        # We specifically hunt for 3 distinct EEG channels
        # If the file has 'EEG1', 'EEG2', 'EEG3', we take those.
        self.target_channels = [
            ["EEG1", "EEG 1", "C4"], # Slot 1
            ["EEG2", "EEG 2", "C3"], # Slot 2
            ["EEG3", "EEG 3", "Fz"]  # Slot 3
        ]
        
        self.samples = []
        self.all_labels = {}
        print(f"Indexing {len(records_list)} files...")
        self._index_files()
        print(f"Indexing complete. Found {len(self.samples)} valid samples.")

    def _index_files(self):
        for file_idx, rec in enumerate(self.records):
            try:
                labels = parse_mesa_xml_labels(rec['xml'])
                self.all_labels[file_idx] = labels
                
                # Filter: Start only after the patient actually falls asleep (Skip long Wake periods)
                non_wake = np.where(labels > 0)[0]
                if len(non_wake) == 0: continue
                start_idx = max(self.history_len, non_wake[0])
                
                for target_epoch in range(start_idx, len(labels)):
                    self.samples.append((file_idx, target_epoch))
            except Exception as e:
                print(f"Skipping {rec['xml']}: {e}")

    def _load_3_eegs(self, file_idx, epoch_idx):
        edf_path = self.records[file_idx]['edf']
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        available = raw.info['ch_names']
        
        # 1. Channel Selection Logic (Unchanged)
        picks = []
        for candidates in self.target_channels:
            found_name = None
            for c in candidates:
                for real in available:
                    if c.lower() in real.lower():
                        found_name = real
                        break
                if found_name: break
            
            # Fallback
            if found_name is None: 
                if len(picks) > 0: found_name = picks[0] 
                else: found_name = available[0]
            
            picks.append(found_name)

        start = epoch_idx * 30
        
        try:
            # 2. Load Raw Data
            data = raw.get_data(picks=picks, tmin=start, tmax=start+30, verbose=False)
            
            # Resample if needed (Unchanged)
            if data.shape[1] != 3000: 
                data = signal.resample(data, 3000, axis=1)

            # ARTIFACT REMOVAL & BAND-PASS FILTERING
            
            # A. Artifact Clipping
            # Clip values > 500uV (0.0005 V) to remove movement spikes
            threshold = 500e-6 
            data = np.clip(data, -threshold, threshold)

            # B. Band-Pass Filter (0.5Hz - 40Hz)
            fs = 100.0
            lowcut = 0.5
            highcut = 40.0
            nyq = 0.5 * fs
            low = lowcut / nyq
            high = highcut / nyq
            
            # Apply Filter
            b, a = butter(4, [low, high], btype='band')
            data = filtfilt(b, a, data, axis=1)
            # =========================================================

        except Exception as e:
            # Fallback (Unchanged)
            data = np.zeros((3, 3000))
            
        return data

    def __getitem__(self, idx):
        file_idx, target_epoch = self.samples[idx]
        
        # 1. LOAD 3 EEG CHANNELS
        data_3ch = self._load_3_eegs(file_idx, target_epoch)
        
        # Normalize
        mean = np.mean(data_3ch, axis=1, keepdims=True)
        std = np.std(data_3ch, axis=1, keepdims=True) + 1e-6
        data_norm = (data_3ch - mean) / std
        
        raw_tensor = torch.tensor(data_norm, dtype=torch.float32)
        spec_tensor = stack_eeg_channels(data_3ch[0], data_3ch[1], data_3ch[2])
        
        # 2. LOAD PAST TRUTH VALUES (History)
        full_labels = self.all_labels[file_idx]
        prev_labels = full_labels[target_epoch - self.history_len : target_epoch]
        
        # Pad if history is short (at start of file)
        if len(prev_labels) < self.history_len:
             prev_labels = np.pad(prev_labels, (self.history_len - len(prev_labels), 0))
             
        prev_labels_tensor = torch.tensor(prev_labels, dtype=torch.long)
        target_label = torch.tensor(full_labels[target_epoch], dtype=torch.long)
        
        return spec_tensor, raw_tensor, prev_labels_tensor, target_label

    def __len__(self):
        return len(self.samples)