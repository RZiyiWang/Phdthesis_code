# Multi-Agent Reinforcement Learning for Market Making: Competition without Collusion

This repository contains the codebase associated with Chapter 5 of the PhD thesis:
"Heterogeneous Multi-Agent Market Making: Self-Interest, Competition, and Hybrid Adaptation"

## Overview
This project extends the single-agent and adversarial frameworks of Chapters 3 and 4
to a hierarchical multi-agent market setting with heterogeneous objectives.

The focus is on analysing strategic interaction among market makers with different
incentive structures, including self-interested agents, competitive agents, and hybrid
agents that adaptively modulate between objectives.

## Code Overview

All code related to Chapter 5 is contained in this directory.
The implementation separates market dynamics, agent roles, reward structures,
and evaluation logic to support controlled analysis of multi-agent interactions.

### Core Market Components
The following files define the shared market dynamics and execution mechanisms:

- `market_environment.py`  
  Defines the core multi-agent market environment.

- `arrival_model.py`  
  Implements the order arrival process.

- `midprice_model.py`  
  Defines the mid-price dynamics.

- `fill_probability_model.py`  
  Models execution probability conditional on quoting decisions.

### Adversarial Environment
- `adversary_gym_env.py`  
- `adversary_market_env.py`  

These files define the adversarial environment used to perturb market conditions
and to evaluate robustness under strategic pressure.

### Market Maker Agent Environments
Each market maker type is implemented with a corresponding market environment
and Gym-compatible wrapper:

- **Agent A (self-interested)**
  - `MMA_market_env.py`
  - `MMA_gym_env.py`

- **Agent B1 (competitive)**
  - `B1_market_env.py`
  - `B1_gym_env.py`

- **Agent B2 (aggressive competitive)**
  - `B2_market_env.py`
  - `B2_gym_env.py`

- **Agent B⋆ (hybrid adaptive agent)**
  - `BStar_market_env.py`
  - `BStar_gym_env.py`

The B⋆ agent dynamically modulates between self-interested and competitive
objectives as described in Chapter 5.

### Benchmark Strategies
The file `strategies.py` contains classical market-making strategies.
In particular, `LinearUtilityTerminalPenaltyStrategy` is used as a fixed benchmark market maker interacting with the adversarial agent.

### Reward Modules
- `reward_utils.py`  
  Defines agent-specific reward formulations.

### Evaluation
- `evaluate_env.py`  
- `evaluate_policy.py`  

These modules implement agent-level, market-level, and interaction metrics used
to analyse performance and strategic behaviour.

## Training
Training is conducted via standalone scripts corresponding to each agent type:

- `train_adversary.py`  
  Trains the adversarial agent.

- `train_MMA.py`  
  Trains the self-interested market maker (Agent A).

- `train_MMB1.py`  
  Trains the competitive market maker (Agent B1).

- `train_MMB2.py`  
  Trains the aggressive competitive market maker (Agent B2).

- `train_MMBSStar.py`  
  Trains the hybrid adaptive market maker (Agent B⋆).

Each training script corresponds directly to the experimental setups reported
in Chapter 5.

### Hybrid Adaptive Agent (B⋆)

The hybrid adaptive market maker (B⋆) is trained using PPO with a custom policy
architecture defined in `CustomBStarPolicy.py`.

The custom policy is designed to support objective modulation between
self-interested and competitive behaviours, as described in Chapter 5.
Policy learning is fully end-to-end and optimised via PPO.

The training entry point for the B⋆ agent is `train_MMBSStar.py`.

