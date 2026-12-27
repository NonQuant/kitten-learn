"""Train a network with your own loop, on the same Dataset the models use."""

from kittenlearn import nn, no_grad, optim
from kittenlearn.datasets import make_moons
from kittenlearn.preprocessing import StandardScaler

ds = make_moons(500, noise=0.2, seed=0)
ds = ds.split(seed=0).preprocess(StandardScaler())

nn.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
opt = optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(20):
    model.train()
    for xb, yb in ds.train.batches(32, seed=epoch):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

    model.eval()
    with no_grad():
        predicted = model(ds.val.X).numpy().argmax(axis=1)
    accuracy = (predicted == ds.val.y_encoded).mean()
    print(f"epoch {epoch + 1:2d}  val accuracy {accuracy:.3f}")
