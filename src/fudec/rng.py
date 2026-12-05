import torch


def new_rng(seed: int, device: torch.device) -> torch.Generator:
    """Initializes a random number generator.

    Args:
        seed (int): Random seed.
        device (torch.device): Device.

    Returns:
        torch.Generator: Random number generator.
    """
    return torch.Generator(device=device).manual_seed(seed)
