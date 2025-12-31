def base_reward(pnl_diff, inventory, final=False, max_inventory=100, zeta=0, eta=0.01):
    """
    Core reward function:

    Non-terminal step:
        R_n = ΔPnL_n - zeta * (inventory / max_inventory)^2

    Terminal step:
        R_T = ΔPnL_T - (zeta + eta) * (inventory / max_inventory)^2

    This encourages agents to:
    - Stay close to zero inventory during training
    - Liquidate positions before episode end (via eta penalty)

    Parameters:
    - pnl_diff: change in mark-to-market portfolio value
    - inventory: current inventory level
    - final: whether this is the terminal timestep
    - max_inventory: normalization bound for inventory
    - zeta: running inventory penalty coefficient
    - eta: terminal inventory penalty coefficient

    Returns:
    - reward: float
    """
    inv_ratio = inventory / max_inventory
    penalty = zeta * (inv_ratio ** 2)
    if final:
        penalty += eta * (inv_ratio ** 2)
    return pnl_diff - penalty

def Adversary_reward(*args, **kwargs):
    """
    Adversary or attacker: tries to reduce agent performance (zero-sum)
    """
    return -base_reward(*args, **kwargs)

def MMA_reward(*args, **kwargs):
    return base_reward(*args, **kwargs)

def MMB1_reward(*args, **kwargs):
    return base_reward(*args, **kwargs)

def MMB2_reward(*args, **kwargs):
    '''
    To reflect the strategic opacity of real-world market participants, agent B2 is only rewarded based on agent A’s profit dynamics, but does not observe any internal variables of A (e.g. inventory or cash).
    This setup forms a realistic zero-sum market game under asymmetric information.
    '''
    return -base_reward(*args, **kwargs)

# reward_utils.py (MMBStar_reward)
def MMBStar_reward(
    pnl_diff_BStar,
    inventory_BStar,
    pnl_diff_A,
    inventory_A,
    final=False,
    max_inventory=100,
    zeta=0.0,
    eta=0.01,
    omega=0.5
):
    
    """
    reward = ω * r_PnL + (1 - ω) * (− r_A)
    """

    reward_self = base_reward(
        pnl_diff=pnl_diff_BStar,
        inventory=inventory_BStar,
        final=final,
        max_inventory=max_inventory,
        zeta=zeta,
        eta=eta
    )

    reward_oppo = base_reward(
        pnl_diff=pnl_diff_A,
        inventory=inventory_A,
        final=final,
        max_inventory=max_inventory,
        zeta=zeta,
        eta=eta
    )

    reward = omega * reward_self + (1.0 - omega) * (-reward_oppo)
    return float(reward)


def MMBStar_reward_penalized(
    pnl_diff_BStar: float,
    inventory_BStar: float,
    pnl_diff_A: float,
    inventory_A: float,
    final: bool = False,
    max_inventory: float = 100.0,
    zeta: float = 0.0,
    eta: float = 0.01,
    omega: float = 0.5,
    penalty_coeff: float = 0.5
) -> float:
    """
    Compute the meta-reward with quadratic omega regularization.

    Parameters:
    - pnl_diff_BStar: change in BStar mark-to-market PnL
    - inventory_BStar: BStar's current inventory
    - pnl_diff_A: change in adversary's PnL
    - inventory_A: adversary's current inventory
    - final: whether this is the terminal timestep
    - max_inventory: normalization bound for inventory
    - zeta: running inventory penalty coefficient
    - eta: terminal inventory penalty coefficient
    - omega: meta-weight in [0,1]
    - penalty_coeff: strength of quadratic penalty on (omega - 0.5)^2

    Returns:
    - reward: float
    """
    # compute self PnL reward
    reward_self = base_reward(
        pnl_diff=pnl_diff_BStar,
        inventory=inventory_BStar,
        final=final,
        max_inventory=max_inventory,
        zeta=zeta,
        eta=eta
    )
    # compute opponent PnL reward
    reward_oppo = base_reward(
        pnl_diff=pnl_diff_A,
        inventory=inventory_A,
        final=final,
        max_inventory=max_inventory,
        zeta=zeta,
        eta=eta
    )

    # linear combination of self and opponent rewards
    base = omega * reward_self + (1.0 - omega) * (-reward_oppo)
    # quadratic penalty encouraging omega ≈ 0.5
    penalty = penalty_coeff * (omega - 0.5) ** 2

    return float(base - penalty)
