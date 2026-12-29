# ==========================================================================================
# Dual-Branch Residual Attention Network for Hyperspectral Image Classification via Adaptive Fourier Decomposition
# ==========================================================================================

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import time
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed):
    """
    Simple seed setting for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DualBranchCNN2D(nn.Module):
    def __init__(self, in_channels_per_branch, num_classes):
        super(DualBranchCNN2D, self).__init__()
        self.in_channels_per_branch = in_channels_per_branch
        
        def build_branch(in_channels):
            return nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU()
                ),
                nn.Sequential(
                    nn.Conv2d(64, 64, kernel_size=3, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU()
                )
            ])

        self.real_branch = build_branch(in_channels_per_branch)
        self.imag_branch = build_branch(in_channels_per_branch)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(64 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward_branch(self, x, branch_modules):
        identity = branch_modules[0](x)
        out = branch_modules[1](identity)
        out = out + identity # Residual
        return self.pool(out).view(x.size(0), -1)

    def forward(self, x):
        x_real = x[:, :self.in_channels_per_branch, :, :]
        x_imag = x[:, self.in_channels_per_branch:, :, :]
        
        feat_real = self.forward_branch(x_real, self.real_branch)
        feat_imag = self.forward_branch(x_imag, self.imag_branch)
        
        feat_combined = torch.cat([feat_real, feat_imag], dim=1)
        return self.classifier(feat_combined)

class HSIDataset(Dataset):
    def __init__(self, data, labels, indices, patch_size=5):
        self.data = data
        self.labels = labels
        self.indices = indices
        self.patch_size = patch_size
        self.n, self.m, self.dim = data.shape
        pad = patch_size // 2
        self.padded_data = np.pad(data, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        flat_idx = self.indices[idx]
        r, c = flat_idx // self.m, flat_idx % self.m
        patch = self.padded_data[r:r + self.patch_size, c:c + self.patch_size, :]
        patch = torch.from_numpy(patch).float().permute(2, 0, 1)
        label = torch.tensor(int(self.labels[flat_idx]) - 1, dtype=torch.long)
        return patch, label


def mapminmax_torch(data, dim=0):
    min_val, _ = torch.min(data, dim=dim, keepdim=True)
    max_val, _ = torch.max(data, dim=dim, keepdim=True)
    range_val = max_val - min_val
    range_val[range_val == 0] = 1
    return (data - min_val) / range_val * 2 - 1


def hilbert_torch(x, dim=-1):
    N = x.shape[dim]
    Xf = torch.fft.fft(x, n=N, dim=dim)
    h = torch.zeros(N, device=x.device, dtype=x.dtype)
    if N % 2 == 0:
        h[0] = h[N // 2] = 1
        h[1:N // 2] = 2
    else:
        h[0] = 1
        h[1:(N + 1) // 2] = 2
    
    h_shape = [1] * x.ndim
    h_shape[dim] = N
    h = h.view(*h_shape)
    return torch.fft.ifft(Xf * h, dim=dim)


def e_a_torch(a, z):
    # a can be complex scalar or tensor, z is complex tensor
    return torch.sqrt(1 - torch.abs(a)**2) / (1 - torch.conj(a) * z)


def inverse_SAFD_torch(an, coef, t, device):
    P, max_level = coef.shape
    G_recovery = torch.zeros((P, len(t)), dtype=torch.complex64, device=device)
    z_t = torch.exp(1j * t)
    for n in range(max_level):
        G_recovery += coef[:, n:n+1] * e_a_torch(an[n], z_t)
    return G_recovery


def FFT_SAFD_torch(s, max_level, M, device):
    P, K = s.shape
    t = torch.linspace(0, 2*np.pi * (1 - 1/K), K, device=device)
    G = hilbert_torch(s, dim=1) if not torch.is_complex(s) else s.clone()
    
    abs_a = torch.linspace(0, 1, int(M) + 1, device=device)[:-1]
    phase_a = t.clone()
    
    # Build lookup indices, simulate G_temp
    z_phase = torch.exp(1j * phase_a)
    z_t = torch.exp(1j * t)
    
    # Precompute Base matrix
    Base = torch.fft.fft(e_a_torch(abs_a[:, None], z_phase[None, :]), dim=1)
    
    an = torch.zeros(max_level + 1, dtype=torch.complex64, device=device)
    coef = torch.zeros((P, max_level + 1), dtype=torch.complex64, device=device)
    
    G_temp = G.clone() # Values on the phase_a grid
    coef[:, 0] = torch.sum(G_temp, dim=1) / K
    
    for n in range(1, max_level + 1):
        e_an_phase = e_a_torch(an[n-1], z_phase)
        G_temp = (G_temp - coef[:, n-1:n-1+1] * e_an_phase) * (1 - torch.conj(an[n-1]) * z_phase) / (z_phase - an[n-1])
        
        fft_temp = torch.fft.fft(G_temp, dim=1)
        S1 = torch.fft.ifft(fft_temp[:, None, :] * Base[None, :, :], dim=2)
        S11 = torch.sum(torch.abs(S1), dim=0) # (M, K)
        
        S2, I1 = torch.max(S11, dim=0) # S2: (K,), I1: (K,)
        I2 = torch.argmax(S2) # scalar
        an[n] = abs_a[I1[I2]] * torch.exp(1j * phase_a[I2])
        
        # Update the original signal G
        e_an_t = e_a_torch(an[n-1], z_t)
        G = (G - coef[:, n-1:n-1+1] * e_an_t) * (1 - torch.conj(an[n-1]) * z_t) / (z_t - an[n-1])
        coef[:, n] = torch.sum(G * torch.conj(e_a_torch(an[n], z_t)), dim=1) / K
        
    return an, coef, t


def SAFD_FB_torch(s, an, t, device):
    P, K = s.shape
    G = hilbert_torch(s, dim=1) if not torch.is_complex(s) else s.clone()
    max_level = len(an)
    z_t = torch.exp(1j * t)
    coef = torch.zeros((P, max_level), dtype=torch.complex64, device=device)
    
    # First coefficient
    coef[:, 0] = torch.sum(G * torch.conj(e_a_torch(an[0], z_t)), dim=1) / K
    for n in range(1, max_level):
        G = (G - coef[:, n-1:n-1+1] * e_a_torch(an[n-1], z_t)) * (1 - torch.conj(an[n-1]) * z_t) / (z_t - an[n-1])
        coef[:, n] = torch.sum(G * torch.conj(e_a_torch(an[n], z_t)), dim=1) / K
        
    return inverse_SAFD_torch(an, coef, t, device), None, coef


def classification_result(test_label, true_label):
    n = len(true_label)
    labelset = np.unique(true_label)
    classnumber = len(labelset)
    classmatrix = np.zeros((classnumber, classnumber))
    for i, label in enumerate(labelset):
        pos = np.where(true_label == label)[0]
        midlabel = test_label[pos]
        for j, label_j in enumerate(labelset):
            classmatrix[i, j] = np.sum(midlabel == label_j)
    diagelement = np.diag(classmatrix)
    sumdiag = np.sum(diagelement)
    OA = sumdiag / n * 100
    row_sums = np.sum(classmatrix, axis=1)
    row_sums[row_sums == 0] = 1
    AA = np.mean(diagelement / row_sums * 100)
    PA = diagelement / row_sums * 100
    col_sums = np.sum(classmatrix, axis=0)
    Rcsum = np.sum(col_sums * row_sums)
    K = (n * sumdiag - Rcsum) / (n * n - Rcsum)
    return OA, AA, K, PA


def fast_fpca(data_3d, n_comp=30):
    """
    data_3d: 3D hyperspectral data
    TM-FPCA dimensionality reduction:
    Due to orthonormalization, the problem simplifies to reducing the dimensionality of the coefficients.
    """
    n, m, bands = data_3d.shape
    flat = data_3d.reshape(-1, bands)
    std = StandardScaler().fit_transform(flat)
    pca_result = PCA(n_components=n_comp, random_state=42).fit_transform(std)
    return pca_result.reshape(n, m, -1)


def main():
    rand_seed = [202601, 202602, 202603, 202604, 202605,
                 202606, 202607, 202608, 202609, 202610]
    data_dir = str(Path(__file__).resolve().parent / 'data') + os.sep
    data = sio.loadmat(data_dir + 'NiliFossae.mat')
    gt_data = sio.loadmat(data_dir + 'NiliFossae_gt.mat')
    spectral = data['NiliFossae'].astype(np.float64)
    gt_img = gt_data['NiliFossae_gt']


    n, m, dim = spectral.shape
    label = gt_img.flatten().astype(np.float64)
    n_class = len(np.unique(label)) - 1
    print(f"\nData loaded successfully. Shape: {n}x{m}x{dim}, Number of classes: {n_class}")

    budget = 10
    Numper = [budget] * n_class
    patch_size = 7
    n_comp_pca = 10

    
    print(f"Training samples per class: {Numper}, Patch Size: {patch_size}, PCA Comp: {n_comp_pca}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    looptime = len(rand_seed)
    with torch.no_grad():
        Spe_tensor = torch.from_numpy(spectral.reshape(n*m, dim).T).float().to(device)
        Spe_tensor = mapminmax_torch(Spe_tensor, dim=1).T
    
    numberoflabel = int(np.max(label))
    OA, AA, KA = np.zeros(looptime), np.zeros(looptime), np.zeros(looptime)
    PAs = np.zeros((looptime, numberoflabel))
    train_times = np.zeros(looptime)
    
    # Compute the number of model parameters
    temp_model = DualBranchCNN2D(n_comp_pca, numberoflabel)
    total_params = sum(p.numel() for p in temp_model.parameters())
    trainable_params = sum(p.numel() for p in temp_model.parameters() if p.requires_grad)
    print(f"Model parameters: Total: {total_params:,}, Trainable: {trainable_params:,}")
    
    total_start = time.time()
    for iter in range(looptime):
        start_iter = time.time()
        set_seed(rand_seed[iter])
            
        print(f"\nRun {iter + 1} / {looptime}...")
        
        traindataNo, testdataNo = [], []
        for i in range(numberoflabel):
            ind = np.where(label == i + 1)[0]
            if len(ind) > 0:
                No = np.random.permutation(len(ind))
                traindataNo.extend(ind[No[:Numper[i]]])
                testdataNo.extend(ind[No[Numper[i]:]])
        
        traindataNo, testdataNo = np.array(traindataNo), np.array(testdataNo)
        
        with torch.no_grad():
            a1, _, t1 = FFT_SAFD_torch(Spe_tensor[traindataNo, :], dim, 50, device)
            f_re1, _, _ = SAFD_FB_torch(Spe_tensor, a1[:min(25, len(a1))], t1, device)
            f_re1_cpu = f_re1.cpu().numpy()
            f_re1_real, f_re1_imag = np.real(f_re1_cpu).reshape(n, m, -1), np.imag(f_re1_cpu).reshape(n, m, -1)
            
            test_spa_pca = np.concatenate([fast_fpca(f_re1_real, n_comp_pca), fast_fpca(f_re1_imag, n_comp_pca)], axis=2)
        
        train_loader = DataLoader(HSIDataset(test_spa_pca, label, traindataNo, patch_size=patch_size), batch_size=64, shuffle=True)
        model = DualBranchCNN2D(n_comp_pca, numberoflabel).to(device)
        criterion, optimizer = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=0.001)
        
        def augment(x):
            if np.random.rand() > 0.5: x = torch.flip(x, [2])
            if np.random.rand() > 0.5: x = torch.flip(x, [3])
            if np.random.rand() > 0.5: x = torch.rot90(x, 1, [2, 3])
            return x

        train_start = time.time()
        model.train()
        for epoch in range(500):
            for inputs, targets in train_loader:
                inputs = augment(inputs).to(device)
                targets = targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
        train_times[iter] = time.time() - train_start
            
        model.eval()
        # Full-image classification: predict a class for every pixel in the whole scene
        test_loader = DataLoader(HSIDataset(test_spa_pca, label, np.arange(n*m), patch_size=patch_size), batch_size=512, shuffle=False)
        preds = []
        with torch.no_grad():
            for inputs, _ in test_loader:
                outputs = model(inputs.to(device))
                _, predicted = torch.max(outputs, 1)
                preds.append(predicted.cpu().numpy())
        
        prelabel = np.concatenate(preds) + 1  # Full-image label map (n*m predictions)
        OA[iter], AA[iter], KA[iter], PAs[iter, :] = classification_result(prelabel[testdataNo], label[testdataNo])
        
        print(f"Results for this run: OA={OA[iter]:.2f}%, AA={AA[iter]:.2f}%, Kappa={KA[iter]:.4f} (time: {time.time() - start_iter:.2f}s)")
    
    # Save all evaluation metrics, including PA
    print("\n" + "=" * 60)
    summary = f"Final classification summary (average over {looptime} runs):\n"
    summary += f"Model parameters: {total_params:,}\n"
    summary += f"Average training time: {np.mean(train_times):.2f}s\n"
    summary += f"\nTotal running time (includes training and testing, 10 runs, Full-image classification): {time.time() - total_start:.2f}s\n"
    summary += "\nAverage per-class accuracy (PA):\n"
    mean_pa = np.mean(PAs, axis=0)
    std_pa = np.std(PAs, axis=0)
    for i, pa in enumerate(mean_pa):
        summary += f"Class {i+1}: {pa:.2f}% ± {std_pa[i]:.2f}%\n"
    summary += f"Average OA: {np.mean(OA):.2f}% ± {np.std(OA):.2f}%\n"
    summary += f"Average AA: {np.mean(AA):.2f}% ± {np.std(AA):.2f}%\n"
    summary += f"Average Kappa: {np.mean(KA):.4f} ± {np.std(KA):.4f}\n"
    
    print(summary)

if __name__ == '__main__':
    main()

