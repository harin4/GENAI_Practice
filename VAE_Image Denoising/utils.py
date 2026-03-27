# utils.py

# =========================
# IMPORTS
# =========================

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# ADD NOISE
# =========================

def add_noise(img, noise_factor=0.3):

    noise = torch.randn_like(img) * noise_factor

    noisy = img + noise

    noisy = torch.clamp(noisy, 0., 1.)

    return noisy


# =========================
# CNN VAE MODEL
# =========================

class VAE(nn.Module):

    def __init__(self, latent_dim=20):

        super(VAE, self).__init__()

        self.latent_dim = latent_dim


        # =====================
        # ENCODER (Conv2d)
        # =====================

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Dropout(0.2),  # Add here
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU()
        )



        self.fc_mu = nn.Linear(64*7*7, latent_dim)

        self.fc_logvar = nn.Linear(64*7*7, latent_dim)


        # =====================
        # DECODER
        # =====================

        self.fc_decode = nn.Linear(latent_dim, 64*7*7)


        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),

            nn.ReLU(),

            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),

            nn.Sigmoid()

        )


    # =====================
    # REPARAMETERIZATION
    # =====================

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5*logvar)

        eps = torch.randn_like(std)

        return mu + eps*std


    # =====================
    # FORWARD
    # =====================

    def forward(self, x):

        x = self.encoder(x)

        x = x.view(x.size(0), -1)

        mu = self.fc_mu(x)

        logvar = self.fc_logvar(x)

        z = self.reparameterize(mu, logvar)

        x = self.fc_decode(z)

        x = x.view(-1, 64, 7, 7)

        x = self.decoder(x)

        return x, mu, logvar


# =========================
# LOSS FUNCTION
# =========================

# def loss_function(recon_x, x, mu, logvar, beta=1):

#     BCE = nn.functional.binary_cross_entropy(

#         recon_x,

#         x,

#         reduction='sum'

#     )

#     KLD = -0.5 * torch.sum(

#         1 + logvar - mu.pow(2) - logvar.exp()

#     )

#     return BCE + beta*KLD


def loss_function(recon_x, x, mu, logvar, beta=4.0):  # Tune beta >1
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + beta * KLD
