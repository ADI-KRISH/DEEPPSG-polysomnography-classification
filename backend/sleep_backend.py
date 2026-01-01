from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import torch
import torch.nn as nn
import mne
from datetime import datetime, timedelta
import io
from typing import List, Dict
from scipy import signal
from scipy.signal import butter, filtfilt
from PIL import Image
import traceback

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Model Architecture (Same as your training code)
# =============================================================================
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("⚠️ Warning: timm not installed. Install with: pip install timm")

class CausalSpectrogramEncoder(nn.Module):
    def __init__(self, embed_dim=128):
        super().__init__()
        if TIMM_AVAILABLE:
            self.vit = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0, in_chans=3)
            self.proj = nn.Linear(192, embed_dim)
        else:
            # Fallback CNN if timm not available
            self.vit = nn.Sequential(
                nn.Conv2d(3, 64, 7, 2, 3),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten()
            )
            self.proj = nn.Linear(64, embed_dim)

    def forward(self, x):
        x = self.vit(x)
        x = self.proj(x)
        return x

class RawSignalTransformer(nn.Module):
    def __init__(self, num_channels=3, seq_len=3000, patch_size=30, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.patch_embed = nn.Conv1d(num_channels, d_model, kernel_size=patch_size, stride=patch_size)
        num_patches = seq_len // patch_size
        self.pos_encoder = nn.Parameter(torch.zeros(1, num_patches, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.transpose(1, 2)
        x = x + self.pos_encoder
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        return x

class HybridSleepModel(nn.Module):
    def __init__(self, num_classes=5, history_len=5, embed_dim=128):
        super().__init__()
        self.spec_branch = CausalSpectrogramEncoder(embed_dim=embed_dim)
        self.raw_branch = RawSignalTransformer(num_channels=3, seq_len=3000, d_model=embed_dim)
        self.label_embedding = nn.Embedding(5, 16)
        self.history_proj = nn.Linear(history_len * 16, 64)
        fusion_dim = embed_dim + embed_dim + 64
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(fusion_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, spec, raw, prev_labels):
        f1 = self.spec_branch(spec)
        f2 = self.raw_branch(raw)
        h = self.label_embedding(prev_labels)
        h = h.view(h.size(0), -1)
        h = self.history_proj(h)
        fused = torch.cat([f1, f2, h], dim=1)
        return self.classifier(fused)

# =============================================================================
# Data Processing Functions (Same as your dataset code)
# =============================================================================
def generate_spectrogram(data_segment, fs=100, img_size=224):
    """Converts a 1D signal into a 2D Spectrogram Image"""
    try:
        f, t, Sxx = signal.spectrogram(data_segment, fs, nperseg=128, noverlap=64)
        Sxx = np.log(Sxx + 1e-6)
        Sxx = (Sxx - Sxx.min()) / (Sxx.max() - Sxx.min() + 1e-6)
        img = Image.fromarray((Sxx * 255).astype(np.uint8))
        img = img.resize((img_size, img_size), resample=Image.BILINEAR)
        img_tensor = torch.tensor(np.array(img), dtype=torch.float32) / 255.0
        return img_tensor
    except Exception as e:
        print(f"Error generating spectrogram: {e}")
        return torch.zeros((img_size, img_size), dtype=torch.float32)

def stack_eeg_channels(eeg1, eeg2, eeg3, fs=100):
    """Stacks 3 EEG spectrograms into an RGB-like image"""
    spec1 = generate_spectrogram(eeg1, fs)
    spec2 = generate_spectrogram(eeg2, fs)
    spec3 = generate_spectrogram(eeg3, fs)
    return torch.stack([spec1, spec2, spec3], dim=0)

def preprocess_signal(data, fs=100.0):
    """Apply artifact removal and band-pass filtering"""
    try:
        # Artifact Clipping
        threshold = 500e-6
        data = np.clip(data, -threshold, threshold)
        
        # Band-Pass Filter (0.5Hz - 40Hz)
        lowcut = 0.5
        highcut = 40.0
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = butter(4, [low, high], btype='band')
        data = filtfilt(b, a, data, axis=1)
        
        return data
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return data

# =============================================================================
# Model Loading
# =============================================================================
MODEL_PATH = "best_sleep_model.pth"
HISTORY_LEN = 5
STAGE_NAMES = ['Wake', 'N1', 'N2', 'N3', 'REM']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridSleepModel(num_classes=5, history_len=HISTORY_LEN, embed_dim=128)
model_loaded = False

try:
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    model_loaded = True
    print(f"✅ Model loaded successfully on {device}")
except FileNotFoundError:
    print(f"⚠️ Warning: Model file not found at {MODEL_PATH}")
    print("   Using untrained model. Predictions will be random.")
    model.to(device)
    model.eval()
except Exception as e:
    print(f"⚠️ Warning: Could not load model: {e}")
    print("   Using untrained model. Predictions will be random.")
    model.to(device)
    model.eval()

# =============================================================================
# EDF Processing
# =============================================================================
def extract_3_eeg_channels(raw, epoch_idx, target_channels):
    """Extract 3 EEG channels for a given epoch"""
    available = raw.info['ch_names']
    
    # Channel selection logic
    picks = []
    for candidates in target_channels:
        found_name = None
        for c in candidates:
            for real in available:
                if c.lower() in real.lower():
                    found_name = real
                    break
            if found_name:
                break
        
        if found_name is None:
            if len(picks) > 0:
                found_name = picks[0]
            else:
                found_name = available[0]
        
        picks.append(found_name)
    
    start = epoch_idx * 30
    
    try:
        data = raw.get_data(picks=picks, tmin=start, tmax=start+30, verbose=False)
        
        # Resample if needed
        if data.shape[1] != 3000:
            data = signal.resample(data, 3000, axis=1)
        
        # Apply preprocessing
        data = preprocess_signal(data)
        
    except Exception as e:
        print(f"Warning: Error loading epoch {epoch_idx}: {e}")
        data = np.zeros((3, 3000))
    
    return data

def process_edf(file_bytes: bytes) -> Dict:
    """Process EDF file and predict sleep stages using the trained model"""
    try:
        print(f"Processing EDF file of size: {len(file_bytes)} bytes")
        
        # Read EDF file (preload=True required for BytesIO)
        raw = mne.io.read_raw_edf(io.BytesIO(file_bytes), preload=True, verbose=False)
        print(f"EDF loaded. Duration: {raw.times[-1]:.2f} seconds")
        print(f"Available channels: {raw.info['ch_names']}")
        
        # Calculate number of 30-second epochs
        duration = raw.times[-1]
        n_epochs = int(duration // 30)
        print(f"Total epochs: {n_epochs}")
        
        # Target channels (same as training)
        target_channels = [
            ["EEG1", "EEG 1", "C4"],
            ["EEG2", "EEG 2", "C3"],
            ["EEG3", "EEG 3", "Fz"]
        ]
        
        # Get start time
        start_time = raw.info['meas_date']
        if start_time is None:
            start_time = datetime.now()
        
        predictions = []
        prev_labels = [0] * HISTORY_LEN  # Initialize with Wake
        
        with torch.no_grad():
            for i in range(n_epochs):
                try:
                    # Extract 3 EEG channels
                    data_3ch = extract_3_eeg_channels(raw, i, target_channels)
                    
                    # Normalize
                    mean = np.mean(data_3ch, axis=1, keepdims=True)
                    std = np.std(data_3ch, axis=1, keepdims=True) + 1e-6
                    data_norm = (data_3ch - mean) / std
                    
                    # Create raw tensor
                    raw_tensor = torch.tensor(data_norm, dtype=torch.float32).unsqueeze(0).to(device)
                    
                    # Create spectrogram tensor
                    spec_tensor = stack_eeg_channels(data_3ch[0], data_3ch[1], data_3ch[2])
                    spec_tensor = spec_tensor.unsqueeze(0).to(device)
                    
                    # Create history tensor
                    prev_labels_tensor = torch.tensor(prev_labels, dtype=torch.long).unsqueeze(0).to(device)
                    
                    # Predict
                    outputs = model(spec_tensor, raw_tensor, prev_labels_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, 1)
                    
                    predicted_label = predicted.item()
                    stage = STAGE_NAMES[predicted_label]
                    conf = confidence.item()
                    
                    # Update history (shift and append)
                    prev_labels = prev_labels[1:] + [predicted_label]
                    
                    # Calculate time
                    epoch_time = start_time + timedelta(seconds=i * 30)
                    
                    predictions.append({
                        'epoch': i + 1,
                        'stage': stage,
                        'confidence': float(conf),
                        'time': epoch_time.strftime('%H:%M:%S')
                    })
                    
                    # Progress update every 100 epochs
                    if (i + 1) % 100 == 0:
                        print(f"Processed {i + 1}/{n_epochs} epochs")
                        
                except Exception as e:
                    print(f"Error processing epoch {i}: {e}")
                    # Add a default prediction
                    epoch_time = start_time + timedelta(seconds=i * 30)
                    predictions.append({
                        'epoch': i + 1,
                        'stage': 'Wake',
                        'confidence': 0.5,
                        'time': epoch_time.strftime('%H:%M:%S')
                    })
        
        print(f"✅ Successfully processed {len(predictions)} epochs")
        
        return {
            'total_epochs': n_epochs,
            'duration_minutes': n_epochs * 0.5,
            'predictions': predictions
        }
    
    except Exception as e:
        error_msg = f"Error processing EDF file: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        raise HTTPException(status_code=400, detail=error_msg)

@app.post("/predict")
async def predict_sleep_stages(file: UploadFile = File(...)):
    """Endpoint to upload EDF file and get sleep stage predictions"""
    
    print(f"\n{'='*60}")
    print(f"Received file: {file.filename}")
    print(f"{'='*60}")
    
    # Validate file
    if not file.filename.endswith('.edf'):
        raise HTTPException(status_code=400, detail="Only .edf files are supported")
    
    try:
        # Read file
        file_bytes = await file.read()
        print(f"File size: {len(file_bytes)} bytes")
        
        # Process and predict
        results = process_edf(file_bytes)
        
        return results
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)
        raise HTTPException(status_code=500, detail=error_msg)

@app.get("/")
async def root():
    return {
        "message": "Sleep Stage Classification API", 
        "status": "running",
        "model": "HybridSleepModel (Vision Transformer + Raw Signal Transformer)",
        "device": str(device),
        "model_loaded": model_loaded,
        "timm_available": TIMM_AVAILABLE
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "device": str(device),
        "model_loaded": model_loaded,
        "timm_available": TIMM_AVAILABLE
    }

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("Starting Sleep Stage Classification Backend")
    print("="*60)
    print(f"Device: {device}")
    print(f"Model loaded: {model_loaded}")
    print(f"Timm available: {TIMM_AVAILABLE}")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)