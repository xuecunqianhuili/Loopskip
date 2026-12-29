"""Optional layerwise transfer to keep Wan UMT5 inference on a busy GPU.

Only embedding row lookup runs on CPU, a bitwise gather. Every arithmetic
operation runs in the upstream encoder on CUDA with its original BF16 weights.
"""
from pathlib import Path
import torch
from loopedwam.models.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder


class _TransferBlock(torch.nn.Module):
    def __init__(self, block, device):
        super().__init__()
        self.block = block
        self.device = device

    def forward(self, *args, **kwargs):
        state = {k: v.to(self.device) for k, v in self.block.state_dict().items()}
        return torch.func.functional_call(self.block, state, args, kwargs, strict=True)


class _EmbeddingRows(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return self.embedding(ids.cpu()).to(ids.device)


def stream_t5(text, device):
    wan = Path(text.wan_dir)
    path = wan / 'models_t5_umt5-xxl-enc-bf16.pth'
    with torch.device('meta'):
        encoder = WanTextEncoder()
    try:
        state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except RuntimeError as exc:
        if 'mmap' not in str(exc):
            raise
        state = torch.load(path, map_location='cpu', weights_only=True)
    encoder.load_state_dict(state, strict=True, assign=True)
    encoder.to(dtype=torch.bfloat16)
    if encoder.shared_pos:
        raise ValueError('Expected Wan2.1 UMT5 with per-block position embeddings')
    encoder.token_embedding = _EmbeddingRows(encoder.token_embedding)
    encoder.norm.to(device)
    encoder.blocks = torch.nn.ModuleList([_TransferBlock(block, device) for block in encoder.blocks])
    text.device = device
    text.encoder = encoder.eval().requires_grad_(False)
    text.tokenizer = HuggingfaceTokenizer(name=str(wan / 'google/umt5-xxl'), seq_len=128, clean='whitespace')
