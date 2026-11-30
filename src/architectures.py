"""Architecture definitions copied verbatim from the trained notebook."""

import torch
from torch import nn

class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim,
        latent_dim,
        num_layers=1
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        # =========================
        # Encoder
        # =========================
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.hidden_to_latent = nn.Linear(
            hidden_dim,
            latent_dim
        )

        # =========================
        # Decoder
        # =========================
        self.latent_to_hidden = nn.Linear(
            latent_dim,
            hidden_dim
        )

        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=input_dim,
            num_layers=num_layers,
            batch_first=True
        )

    # =========================
    # Latent representation
    # =========================
    def encode(self, x):

        _, (hidden, _) = self.encoder(x)

        hidden = hidden[-1]

        latent = self.hidden_to_latent(hidden)

        return latent

    # =========================
    # Sequence reconstruction
    # =========================
    def decode(self, latent, seq_len):

        hidden_dec = self.latent_to_hidden(latent)

        hidden_dec = hidden_dec.unsqueeze(1).repeat(
            1, seq_len, 1
        )

        output, _ = self.decoder(hidden_dec)

        return output

    # =========================
    # Forward pass
    # =========================
    def forward(self, x):

        latent = self.encode(x)

        output = self.decode(latent, x.size(1))

        return output


class DenseAutoencoder(nn.Module):

    def __init__(self, input_dim=950, latent_dim=8):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # =========================
        # Encoder
        # =========================

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 32),
            nn.ReLU(),

            nn.Linear(32, latent_dim)
        )

        # =========================
        # Decoder
        # =========================

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, 32),
            nn.ReLU(),

            nn.Linear(32, 128),
            nn.ReLU(),

            nn.Linear(128, input_dim)
        )

    # Extract latent representations
    def encode(self, x):

        x = x.reshape(x.size(0), -1)

        return self.encoder(x)

    # Reconstruct input
    def decode(self, z):

        return self.decoder(z)

    # Complete forward pass
    def forward(self, x):

        latent = self.encode(x)

        reconstructed = self.decode(latent)

        return reconstructed.reshape_as(x)


class LSTMAutoencoderV2(nn.Module):

    def __init__(
        self,
        input_dim=19,
        hidden_dim=64,
        latent_dim=8
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # =========================
        # Encoder
        # =========================

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.hidden_to_latent = nn.Linear(
            hidden_dim,
            latent_dim
        )

        # =========================
        # Decoder initialization
        # =========================

        self.latent_to_hidden = nn.Linear(
            latent_dim,
            hidden_dim
        )

        self.latent_to_cell = nn.Linear(
            latent_dim,
            hidden_dim
        )

        # =========================
        # Decoder
        # =========================

        self.decoder = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.output_layer = nn.Linear(
            hidden_dim,
            input_dim
        )

    # Extract latent representation
    def encode(self, x):

        _, (hidden, _) = self.encoder(x)

        latent = self.hidden_to_latent(
            hidden[-1]
        )

        return latent

    # Reconstruct temporal sequence
    def decode(self, z, seq_len):

        h0 = torch.tanh(
            self.latent_to_hidden(z)
        ).unsqueeze(0)

        c0 = self.latent_to_cell(z).unsqueeze(0)

        decoder_input = z.unsqueeze(1).repeat(
            1, seq_len, 1
        )

        decoded, _ = self.decoder(
            decoder_input,
            (h0, c0)
        )

        reconstructed = self.output_layer(
            decoded
        )

        return reconstructed

    # Complete forward pass
    def forward(self, x):

        z = self.encode(x)

        reconstructed = self.decode(
            z, x.size(1)
        )

        return reconstructed


class VariationalAutoencoder(nn.Module):

    def __init__(self, input_dim=950, latent_dim=8):

        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # =========================
        # Encoder
        # =========================

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 32),
            nn.ReLU()
        )

        # Latent distribution parameters
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)

        # =========================
        # Decoder
        # =========================

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, 32),
            nn.ReLU(),

            nn.Linear(32, 128),
            nn.ReLU(),

            nn.Linear(128, input_dim)
        )

    # Estimate latent distribution
    def encode_distribution(self, x):

        x = x.reshape(x.size(0), -1)

        hidden = self.encoder(x)

        mu = self.fc_mu(hidden)

        logvar = self.fc_logvar(hidden)

        logvar = torch.clamp(logvar, -10, 10)

        return mu, logvar

    # Deterministic latent representation
    def encode(self, x):

        mu, _ = self.encode_distribution(x)

        return mu

    # Reparameterization trick
    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    # Reconstruct latent vector
    def decode(self, z):

        return self.decoder(z)

    # Complete forward pass
    def forward(self, x):

        mu, logvar = self.encode_distribution(x)

        if self.training:

            z = self.reparameterize(mu, logvar)

        else:

            z = mu

        reconstructed = self.decode(z)

        reconstructed = reconstructed.reshape_as(x)

        return reconstructed, mu, logvar
