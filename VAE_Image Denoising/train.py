import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from utils import VAE, add_noise, loss_function
# train.py



# LOAD DATASET

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.MNIST(

    root='./data',

    train=True,

    download=True,

    transform=transform

)

train_loader = torch.utils.data.DataLoader(

    train_dataset,

    batch_size=128,

    shuffle=True

)


# =========================
# INITIALIZE MODEL
# =========================

model = VAE()

optimizer = optim.Adam(

    model.parameters(),

    lr=0.001

)


epochs = 50

loss_list = []


# =========================
# TRAINING LOOP
# =========================

print("Training Started...")


for epoch in range(epochs):

    total_loss = 0


    for img, _ in train_loader:


        noisy_img = add_noise(img)


        recon, mu, logvar = model(noisy_img)


        loss = loss_function(recon, img, mu, logvar)


        optimizer.zero_grad()

        loss.backward()

        optimizer.step()


        total_loss += loss.item()


    print(f"Epoch {epoch+1}, Loss: {total_loss}")

    loss_list.append(total_loss)


print("Training Finished!")


# =========================
# SAVE MODEL
# =========================

torch.save(

    model.state_dict(),

    "outputs/vae_model.pth"

)

print("Model Saved!")


# =========================
# SAVE LOSS GRAPH
# =========================

plt.plot(loss_list)

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.savefig("outputs/loss.png")

plt.show()


print("Loss Graph Saved!")