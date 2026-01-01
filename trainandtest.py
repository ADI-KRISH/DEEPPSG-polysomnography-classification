import os
import time
import datetime
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import random
from torch.utils.data import DataLoader

# --- IMPORTS FROM YOUR FILES ---
from ndataset import MesaLazyDataset 
from nmodel import HybridSleepModel

# --- CONFIGURATION ---
# 📝 EDIT THESE PATHS TO MATCH YOUR FOLDERS
EDF_DIR = r"D:/mesa/edfs"
XML_DIR = r"D:/mesa/annotations-events-nsrr/annotations-events-nsrr"
OUTPUT_DIR = r"D:/mesa/results_split_80_20"  # Logs and model will go here

# --- HYPERPARAMETERS ---
BATCH_SIZE = 8    
LEARNING_RATE = 1e-4
EPOCHS = 4        
TRAIN_SPLIT = 0.8  # 80% Training, 20% Validation

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)
LOG_FILE = os.path.join(OUTPUT_DIR, "training_log.txt")
SAVE_PATH = os.path.join(OUTPUT_DIR, "best_val_model.pth")

class DualLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8')  

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def print_w_time(self, text):
        """Prints text with a timestamp [HH:MM:SS]"""
        current_time = datetime.datetime.now().strftime("%H:%M:%S")
        self.write(f"[{current_time}] {text}\n")

sys.stdout = DualLogger(LOG_FILE)
logger = sys.stdout

def format_time(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))

def evaluate(model, loader, criterion, device):
    """Helper function to evaluate model on validation set"""
    model.eval()
    total_loss = 0
    correct = 0
    total_samples = 0
    
    with torch.no_grad():
        for specs, raws, prev_labels, targets in loader:
            specs, raws, prev_labels, targets = specs.to(device), raws.to(device), prev_labels.to(device), targets.to(device)
            
            outputs = model(specs, raws, prev_labels)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total_samples += targets.size(0)
            
    avg_loss = total_loss / len(loader)
    accuracy = 100 * correct / total_samples
    return avg_loss, accuracy

def main():
    # --- Step 1: Device Setup ---
    logger.print_w_time("="*60)
    logger.print_w_time("STEP 1: Hardware Check")
    logger.print_w_time("="*60)
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.print_w_time(f"✅ Device Selected: GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        logger.print_w_time("⚠️ Device Selected: CPU (This will be slow!)")

    # --- Step 2: File Discovery ---
    logger.print_w_time("\n" + "="*60)
    logger.print_w_time("STEP 2: Scanning Data Directory")
    logger.print_w_time("="*60)
    
    if not os.path.exists(EDF_DIR):
        logger.print_w_time(f"❌ ERROR: EDF Directory not found at: {EDF_DIR}")
        return

    all_records = []
    files = os.listdir(EDF_DIR)
    
    for f in files:
        if f.endswith('.edf'):
            base = f.replace('.edf', '')
            xml_name = base + '-nsrr.xml' 
            xml_file = os.path.join(XML_DIR, xml_name)
            edf_file = os.path.join(EDF_DIR, f)
            
            if os.path.exists(xml_file):
                all_records.append({'edf': edf_file, 'xml': xml_file})
    
    if not all_records:
        logger.print_w_time("❌ No matching pairs found.")
        return

    total_files = len(all_records)
    logger.print_w_time(f"✅ Found {total_files} total patient files.")

    # --- Step 3: Splitting Dataset (80/20) ---
    logger.print_w_time("\n" + "="*60)
    logger.print_w_time(f"STEP 3: Splitting Dataset ({int(TRAIN_SPLIT*100)}% Train / {100 - int(TRAIN_SPLIT*100)}% Val)")
    logger.print_w_time("="*60)

    # Shuffle ensures random split
    random.seed(42) # Fixed seed for reproducibility
    random.shuffle(all_records)

    split_idx = int(total_files * TRAIN_SPLIT)
    train_records = all_records[:split_idx]
    val_records = all_records[split_idx:]

    logger.print_w_time(f"📚 Training Files:   {len(train_records)}")
    logger.print_w_time(f"🧪 Validation Files: {len(val_records)}")

    # --- Step 4: Indexing Datasets ---
    logger.print_w_time("\n" + "="*60)
    logger.print_w_time("STEP 4: Indexing Epochs (Parsing XMLs)")
    logger.print_w_time("="*60)
    
    start_time = time.time()
    
    logger.print_w_time("... Indexing Training Set ...")
    train_dataset = MesaLazyDataset(train_records, history_len=5)
    
    logger.print_w_time("... Indexing Validation Set ...")
    val_dataset = MesaLazyDataset(val_records, history_len=5)
    
    elapsed = time.time() - start_time
    logger.print_w_time(f"✅ Indexing Complete in {elapsed:.2f} seconds.")
    logger.print_w_time(f"📊 Train Samples: {len(train_dataset):,}")
    logger.print_w_time(f"📊 Val Samples:   {len(val_dataset):,}")

    # --- Step 5: Loaders ---
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # --- Step 6: Model & Training ---
    model = HybridSleepModel(num_classes=5, history_len=5, embed_dim=128).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)

    best_val_acc = 0.0

    logger.print_w_time("\n" + "="*60)
    logger.print_w_time("STEP 6: Starting Training Loop")
    logger.print_w_time("="*60)

    for epoch in range(EPOCHS):
        logger.print_w_time(f"\n🚀 STARTING EPOCH {epoch+1}/{EPOCHS}")
        epoch_start = time.time()
        
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0
        correct = 0
        total_samples = 0
        total_batches = len(train_loader)

        for batch_i, (specs, raws, prev_labels, targets) in enumerate(train_loader):
            specs, raws, prev_labels, targets = specs.to(device), raws.to(device), prev_labels.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(specs, raws, prev_labels) 
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total_samples += targets.size(0)
            
            # Log every 100 batches
            if (batch_i + 1) % 100 == 0:
                current_acc = 100 * correct / total_samples
                elapsed_epoch = time.time() - epoch_start
                logger.print_w_time(f"   [Train] Batch {batch_i+1}/{total_batches} | Loss: {loss.item():.4f} | Acc: {current_acc:.1f}%")

        # --- VALIDATION PHASE ---
        logger.print_w_time("⏳ Running Validation...")
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        # --- EPOCH SUMMARY ---
        epoch_dur = time.time() - epoch_start
        train_acc = 100 * correct / total_samples
        avg_train_loss = train_loss / len(train_loader)

        logger.print_w_time("-" * 40)
        logger.print_w_time(f"🏁 EPOCH {epoch+1} FINISHED in {format_time(epoch_dur)}")
        logger.print_w_time(f"📈 Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        logger.print_w_time(f"📉 Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        # --- SAVE BEST MODEL (Based on Validation Accuracy) ---
        if val_acc > best_val_acc:
            logger.print_w_time(f"🎉 New Best Validation Accuracy! ({best_val_acc:.2f}% -> {val_acc:.2f}%)")
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            logger.print_w_time(f"💾 Model saved to {SAVE_PATH}")
        else:
            logger.print_w_time(f"   (No improvement. Best Val Acc: {best_val_acc:.2f}%)")

    logger.print_w_time("\n" + "="*60)
    logger.print_w_time("✅ TRAINING COMPLETE")
    logger.print_w_time(f"💾 Final Best Model: {SAVE_PATH}")
    logger.print_w_time("="*60)

if __name__ == "__main__":
    main()