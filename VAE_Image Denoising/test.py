import torch
import matplotlib.pyplot as plt

from utils import VAE, add_noise

# test.py

# =========================
# IMPORT LIBRARIES
# =========================

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import numpy as np
from utils import VAE, add_noise


# =========================
# LOAD MODEL
# =========================

model = VAE()

model.load_state_dict(
    torch.load("outputs/vae_model.pth")
)

model.eval()

print("Model Loaded!")


# =========================
# LOAD DATASET
# =========================

transform = transforms.ToTensor()

dataset = torchvision.datasets.MNIST(

    root='./data',

    train=False,

    download=True,

    transform=transform

)

loader = torch.utils.data.DataLoader(

    dataset,

    batch_size=1,

    shuffle=True

)

# Encode to latent
model.eval()
latents = []
labels = []
with torch.no_grad():
    for img, label in loader:
        noisy_img = add_noise(img)
        _, mu, _ = model(noisy_img)
        latents.append(mu.cpu().numpy())
        labels.append(label.numpy())
latents = np.concatenate(latents)
labels = np.concatenate(labels)

# PCA
pca = PCA(n_components=2)
latent_pca = pca.fit_transform(latents)
plt.scatter(latent_pca[:,0], latent_pca[:,1], c=labels, cmap='tab10')
plt.title('PCA Latent Space')
plt.savefig('outputs/pca_latent.png')
plt.show()

# t-SNE (optional)
tsne = TSNE(n_components=2, perplexity=30)
latent_tsne = tsne.fit_transform(latents[:2000])  # Subsample for speed
plt.scatter(latent_tsne[:,0], latent_tsne[:,1], c=labels[:2000], cmap='tab10')
plt.title('t-SNE Latent Space')
plt.savefig('outputs/tsne_latent.png')
plt.show()

# =========================
# TEST DENOISING
# =========================

img, _ = next(iter(loader))

noisy_img = add_noise(img)

recon, _, _ = model(noisy_img)


plt.figure(figsize=(10,3))


# Original

plt.subplot(1,3,1)

plt.title("Original")

plt.imshow(img.squeeze(), cmap="gray")


# Noisy

plt.subplot(1,3,2)

plt.title("Noisy")

plt.imshow(noisy_img.squeeze(), cmap="gray")


# Denoised

plt.subplot(1,3,3)

plt.title("Denoised")

plt.imshow(recon.view(28,28).detach(), cmap="gray")


plt.savefig("outputs/denoised.png")

plt.show()


print("Denoised image saved!")


# =========================
# GENERATE NEW IMAGE
# =========================

z = torch.randn(1,20)
x = model.fc_decode(z)

x = x.view(-1,64,7,7)

generated = model.decoder(x)

plt.imshow(generated.view(28,28).detach(), cmap="gray")

plt.title("Generated Image")

plt.savefig("outputs/generated.png")

plt.show()


print("Generated image saved!")


# =========================
# LATENT INTERPOLATION
# =========================

z1 = torch.randn(1,20)

z2 = torch.randn(1,20)


plt.figure(figsize=(10,2))


for i, alpha in enumerate(torch.linspace(0,1,5)):

    z = z1*alpha + z2*(1-alpha)
    x = model.fc_decode(z)

    x = x.view(-1,64,7,7)

    img = model.decoder(x)
    plt.subplot(1,5,i+1)

    plt.imshow(img.view(28,28).detach(), cmap="gray")

    plt.axis("off")


plt.savefig("outputs/interpolation.png")

plt.show()


print("Interpolation saved!")