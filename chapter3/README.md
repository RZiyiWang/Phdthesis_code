# Robust Market Making: To Quote, or not To Quote

This repository contains the codebase associated with Chapter 3 of the PhD thesis:
"Flexible-Action Market Making under Adversarial Reinforcement Learning"

## Overview
The project studies market making in a simulated limit order book under adversarial reinforcement learning.
The key contribution is the introduction of a flexible action space that allows market makers to:
- quote on both sides
- quote on a single side
- choose not to quote

The goal is to examine robustness under adversarial perturbations by comparing flexible action spaces with always-quoting market makers.

## Code Overview

All code related to Chapter 3 is contained in this repository.
The implementation follows a modular design separating market dynamics, agent logic, adversarial environments, and training scripts.

### Market Dynamics
The file `dynamics.py` defines the stochastic processes governing the market:

- **ExecutionDynamics**
  All experiments in Chapter 3 use the Poisson process.

- **PriceDynamics**
  Implemented via `BrownianMotionWithDrift`.
  The drift parameter is a key experimental variable controlled by the adversary.

- **ASDynamics**
  A unified dynamics module combining execution and price dynamics.

### Adversarial Environments
The file `adversaryEnv.py` implements four adversarial settings, where the adversary can perturb:
- parameter A only
- parameter B only
- parameter K only
- parameters A, B, and K jointly

These environments are used to train adversarial agents under different model-ambiguity scenarios.

### Market Maker Environments
The file `marketMakerEnv.py` defines six market maker environments:
- fixed adversary
- random adversary
- adversary controlling A
- adversary controlling B
- adversary controlling K
- adversary controlling A, B, and K

It also includes the evaluation environment used for testing trained market makers.

### Flexible Action Space Environments
The file `allowNotQuoteEnv.py` extends the market maker environments to support flexible action spaces:
- six environments for 2-action market makers and their evaluation environment
- six environments for 4-action market makers and their evaluation environment

### Benchmark Strategies
The file `strategies.py` contains classical market-making strategies.
In particular, `LinearUtilityTerminalPenaltyStrategy` is used as a fixed benchmark market maker interacting with the adversarial agent.

### Agents
- `agents.py` implements the SAC agent used by:
  - the adversarial agent
  - always-quoting market makers

- `QuoteAgent.py` implements the DQN agent used by:
  - 2-action market makers
  - 4-action market makers

Hyperparameters for these agents are defined in `constants.py`.

### Evaluation Utilities
The file `utils.py` contains evaluation functions and metrics used to analyse trained policies.

## Training
Model training is conducted via Jupyter notebooks:

- `trainAdversary.ipynb`
  Trains adversarial agents under specified perturbation settings.

- `trainMarketMaker.ipynb`
  Trains always-quoting market makers.

- `train2action_MarketMaker.ipynb`
  Trains market makers with a 2-action space.

- `train4action_MarketMaker.ipynb`
  Trains market makers with a 4-action space.

Each notebook corresponds directly to the experimental setups reported in Chapter 3.