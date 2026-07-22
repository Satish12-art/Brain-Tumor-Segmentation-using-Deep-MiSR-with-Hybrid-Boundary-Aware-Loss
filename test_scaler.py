import torch
import torch.nn as nn

model = nn.Linear(10, 10).cuda()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
scaler = torch.amp.GradScaler('cuda')

# Batch 1 (has nan grad)
loss = model(torch.randn(10, 10).cuda()).sum()
scaler.scale(loss).backward()
scaler.unscale_(optimizer)

# Simulating has_nan_grad
print("Simulating has_nan_grad...")
optimizer.zero_grad()
scaler.update()

# Batch 2
try:
    loss = model(torch.randn(10, 10).cuda()).sum()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    print("Batch 2 successful!")
except Exception as e:
    print("Error:", e)
