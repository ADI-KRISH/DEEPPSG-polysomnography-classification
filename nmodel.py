import torch
import torch.nn as nn
import timm

# Branch 1: Vision Transformer (For Spectrograms)
class CausalSpectrogramEncoder(nn.Module):
    def __init__(self, embed_dim=128):
        super().__init__()
        # Input: (Batch, 3, 224, 224)
        self.vit = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=0, in_chans=3)
        self.proj = nn.Linear(192, embed_dim)

    def forward(self, x):
        x = self.vit(x)
        x = self.proj(x)
        return x

# Branch 2: Raw Signal Transformer (For Voltage Lines) - NEW
class RawSignalTransformer(nn.Module):
    def __init__(self, num_channels=3, seq_len=3000, patch_size=30, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        
        self.patch_embed = nn.Conv1d(num_channels, d_model, kernel_size=patch_size, stride=patch_size)
        
        num_patches = seq_len // patch_size
        self.pos_encoder = nn.Parameter(torch.zeros(1, num_patches, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x shape: (Batch, 3, 3000)
        
        # 1. Create Tokens
        x = self.patch_embed(x) # -> (Batch, 128, 100)
        x = x.transpose(1, 2)   # -> (Batch, 100, 128)
        
        # 2. Add Position Info
        x = x + self.pos_encoder
        
        # 3. Transformer
        x = self.transformer_encoder(x)
        
        # 4. Global Pool (Summarize)
        x = x.mean(dim=1) 
        return x

# 
# Main Model: Fusion & Classifier
class HybridSleepModel(nn.Module):
    def __init__(self, num_classes=5, history_len=5, embed_dim=128):
        super().__init__()
        
        # Branch A: Vision
        self.spec_branch = CausalSpectrogramEncoder(embed_dim=embed_dim)
        
        # Branch B: Signal Transformer
        self.raw_branch = RawSignalTransformer(num_channels=3, seq_len=3000, d_model=embed_dim)
        
        # Branch C: History Embedding
        self.label_embedding = nn.Embedding(5, 16) 
        self.history_proj = nn.Linear(history_len * 16, 64)
        
        # Fusion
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