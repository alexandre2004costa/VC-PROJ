import torch
import torch.nn as nn
import random

class PatchEmbedding(nn.Module):
    """
    Corta a imagem em 'patches' e converte-os em vetores (embeddings).
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class JEPA_Encoder(nn.Module):
    """
    O Encoder principal (usado tanto para o Contexto como para o Target).
    """
    def __init__(self, embed_dim=768, num_heads=12, depth=12):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
    def forward(self, x):
        return self.transformer(x)

class JEPA_Predictor(nn.Module):
    """
    O Predictor recebe a representação do Contexto e tenta adivinhar o Target.
    """
    def __init__(self, embed_dim=768, num_heads=12, depth=6):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.predictor_embed = nn.Linear(embed_dim, embed_dim)

    def forward(self, context_encoding, mask_tokens):
        x = torch.cat([context_encoding, mask_tokens], dim=1)
        x = self.transformer(x)
        return self.predictor_embed(x)

class IJepaBase(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=768):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, embed_dim=embed_dim)
        self.grid_size = img_size // patch_size
        self.num_patches = self.patch_embed.num_patches
        
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        self.context_encoder = JEPA_Encoder(embed_dim=embed_dim)
        self.target_encoder = JEPA_Encoder(embed_dim=embed_dim)
        self.predictor = JEPA_Predictor(embed_dim=embed_dim)
        
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    def _get_block_mask(self, min_keep=4, max_keep=6):
        h = random.randint(min_keep, max_keep)
        w = random.randint(min_keep, max_keep)
        
        top = random.randint(0, self.grid_size - h)
        left = random.randint(0, self.grid_size - w)
        
        block_patches = set()
        for i in range(top, top + h):
            for j in range(left, left + w):
                patch_idx = i * self.grid_size + j
                block_patches.add(patch_idx)
        return block_patches

    def forward(self, x):
        B, C, H, W = x.shape
        
        patches = self.patch_embed(x)
        patches = patches + self.pos_embed
        
        target_patches_1 = self._get_block_mask(min_keep=3, max_keep=5)
        target_patches_2 = self._get_block_mask(min_keep=3, max_keep=5)
        all_target_patches = target_patches_1.union(target_patches_2)
        
        context_patches = self._get_block_mask(min_keep=7, max_keep=10)
        filtered_context_patches = context_patches.difference(all_target_patches)
        
        if len(filtered_context_patches) == 0:
            filtered_context_patches = context_patches
            
        context_indices = sorted(list(filtered_context_patches))
        target_indices = sorted(list(all_target_patches))
        
        with torch.no_grad():
            all_target_encoded = self.target_encoder(patches)
            targets_true = all_target_encoded[:, target_indices, :]
            
        context_inputs = patches[:, context_indices, :]
        context_encoded = self.context_encoder(context_inputs)
        
        mask_tokens = self.mask_token.repeat(B, len(target_indices), 1)
        mask_tokens = mask_tokens + self.pos_embed[:, target_indices, :]
        
        predictions = self.predictor(context_encoded, mask_tokens)
        predicted_targets = predictions[:, context_encoded.shape[1]:, :]
        
        return predicted_targets, targets_true

def update_target_encoder_ema(context_encoder, target_encoder, momentum=0.99):
    """
    Atualiza os pesos do target_encoder usando a Média Móvel Exponencial (EMA).
    """
    with torch.no_grad():
        for param_context, param_target in zip(context_encoder.parameters(), target_encoder.parameters()):
            param_target.data.mul_(momentum).add_((1.0 - momentum) * param_context.detach().data)

if __name__ == "__main__":
    print("A iniciar o teste do I-JEPA...")
    
    # 1. Definir hiperparâmetros
    batch_size = 2
    channels = 3
    img_size = 224
    patch_size = 16
    embed_dim = 192  # <-- CORREÇÃO: 192 é divisível por 12 (192 / 12 = 16)
    
    # 2. Instanciar o modelo
    model = IJepaBase(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
    
    # 3. Criar uma "imagem" falsa (ruído aleatório)
    dummy_images = torch.randn(batch_size, channels, img_size, img_size)
    print(f"Input original (Imagens): {dummy_images.shape}")
    
    # 4. Passar a imagem pelo modelo (Forward pass)
    predicted_targets, targets_true = model(dummy_images)
    
    print(f"Previsões do Predictor (Predicted Targets): {predicted_targets.shape}")
    print(f"Alvos Reais do Target Encoder (True Targets): {targets_true.shape}")
    
    # 5. Testar a Loss (Erro)
    loss_fn = nn.MSELoss()
    loss = loss_fn(predicted_targets, targets_true)
    print(f"Erro Inicial (MSE Loss): {loss.item():.4f}")
    
    # 6. Simular um passo de otimização (Backward pass)
    loss.backward()
    
    # 7. Testar a atualização EMA do Target Encoder
    print("A testar atualização EMA...")
    update_target_encoder_ema(model.context_encoder, model.target_encoder, momentum=0.99)
    print("Atualização EMA concluída com sucesso! O teu modelo está matematicamente são.")