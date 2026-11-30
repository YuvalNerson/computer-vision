import torch
import torch.nn.functional as F


def sim(z_i, z_j):
    """Cosine similarity of two embedding vectors."""
    return F.cosine_similarity(z_i, z_j, dim=0)


def sim_positive_pairs(out_left, out_right):
    """Return cosine similarity for each corresponding augmented pair."""
    return F.cosine_similarity(out_left, out_right, dim=1).unsqueeze(1)


def compute_sim_matrix(out):
    """All pairwise cosine similarities, including the diagonal."""
    normalized = F.normalize(out, dim=1)
    return normalized @ normalized.T


def simclr_loss_naive(out_left, out_right, tau):
    """NT-Xent loss computed separately for every anchor."""
    n = out_left.shape[0]
    out = torch.cat((out_left, out_right), dim=0)
    loss = out.new_zeros(())
    for anchor in range(2 * n):
        positive = (anchor + n) % (2 * n)
        logits = torch.stack([sim(out[anchor], out[j]) for j in range(2 * n)]) / tau
        keep = torch.arange(2 * n, device=out.device) != anchor
        loss = loss + torch.logsumexp(logits[keep], dim=0) - logits[positive]
    return loss / (2 * n)


def simclr_loss_vectorized(out_left, out_right, tau, device="cuda"):
    """Stable NT-Xent loss, with each anchor excluded from its denominator."""
    n = out_left.shape[0]
    out = torch.cat((out_left, out_right), dim=0)
    logits = compute_sim_matrix(out) / tau
    diagonal = torch.eye(2 * n, dtype=torch.bool, device=out.device)
    logits = logits.masked_fill(diagonal, float("-inf"))
    targets = (torch.arange(2 * n, device=out.device) + n) % (2 * n)
    return F.cross_entropy(logits, targets)
