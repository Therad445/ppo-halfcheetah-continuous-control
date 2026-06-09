import numpy as np


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Compute Generalized Advantage Estimation.

    Parameters
    ----------
    rewards : array-like
        Rewards r_t.
    values : array-like
        Value estimates V(s_t). Should have length len(rewards) + 1
        if bootstrap value is included.
    dones : array-like
        Episode termination flags.
    gamma : float
        Discount factor.
    lam : float
        GAE lambda.

    Returns
    -------
    advantages : np.ndarray
        Estimated advantages.
    returns : np.ndarray
        Value targets: advantages + values[:-1].
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)

    advantages = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0

    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        advantages[t] = gae

    returns = advantages + values[:-1]
    return advantages, returns
