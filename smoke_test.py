import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("facebook/dinov2-with-registers-base")
model = model.cuda().eval()
for p in model.parameters():
    p.requires_grad = False

# Read the geometry off the config instead of hardcoding it.
patch = model.config.patch_size
n_skip = 1 + model.config.num_register_tokens   # CLS + registers
print(f"patch_size={patch}  hidden={model.config.hidden_size}  "
      f"registers={model.config.num_register_tokens}  "
      f"layers={model.config.num_hidden_layers}")

x = torch.randn(2, 3, 518, 518, device="cuda")

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model(pixel_values=x, output_hidden_states=True)

print("last_hidden_state:", out.last_hidden_state.shape)
print("num hidden_states:", len(out.hidden_states))

h = w = 518 // patch
patches = out.last_hidden_state[:, n_skip:, :]
print("patches:", patches.shape)

grid = patches.reshape(patches.shape[0], h, w, -1).permute(0, 3, 1, 2)
print("grid:", grid.shape)

assert patches.shape[1] == h * w, "token count doesn't match the patch grid"

print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")