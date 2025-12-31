# ARL-Based Multi-Action Market Making with Hawkes Processes and Variable Volatility

This repository contains the codebase associated with Chapter 4 of the PhD thesis:
"Market Making under Complex Dynamics: Hawkes-Driven Execution and
Cross-Volatility Generalization"

## Overview
This project extends the adversarial reinforcement learning framework of Chapter 3
by introducing Hawkes-driven execution dynamics and by evaluating market-making policies across different volatility regimes.

The focus is on assessing robustness and generalization when agents trained under
one volatility condition are evaluated under different market regimes.

## Code Overview

All code related to Chapter 4 is contained in this repository.
The implementation follows the same modular design as Chapter 3, with extensions
to support Hawkes-driven execution dynamics and volatility variation.

### Market Dynamics
The file `dynamics.py` defines the stochastic processes governing the market:

- **ExecutionDynamics**
  All experiments in Chapter 4 use the Hawkes process.

- **PriceDynamics**
  Implemented via `BrownianMotionWithDrift`.
  Both drift and volatility are key experimental variables.

- **ASDynamics**
  A unified dynamics module combining execution and price dynamics.

### Adversarial Environments
The file `adversaryEnv.py` implements four adversarial settings, where the adversary can perturb:
- parameter A only
- parameter B only
- parameter K only
- parameters A, B, and K jointly

These environments are used to train adversarial agents under Hawkes-driven dynamics.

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
- six environments for 2-action market makers and their evaluation environments
- six environments for 4-action market makers and their evaluation environments


### Benchmark Strategies
The file `strategies.py` contains classical market-making strategies.
In particular, `LinearUtilityTerminalPenaltyStrategy` is used as a fixed benchmark
market maker interacting with the adversarial agent.

### Agents
- `continualAgent.py` implements the SAC agent used by:
  - the adversarial agent
  - always-quoting market makers

- `QuoteAgent.py` implements the DQN agent used by:
  - 2-action market makers
  - 4-action market makers

Hyperparameters for these agents are defined in `constants.py`.

### Evaluation Utilities
The file `utils.py` contains evaluation functions and metrics used to analyse
policy performance across different volatility regimes.

## Training
Model training is conducted via Jupyter notebooks:

- `trainAdversary.ipynb`
  Trains adversarial agents under Hawkes-driven execution dynamics.

- `trainMarketMaker.ipynb`
  Trains always-quoting market makers.

- `train2action_MarketMaker.ipynb`
  Trains market makers with a 2-action space.

- `train4action_MarketMaker.ipynb`
  Trains market makers with a 4-action space.

Each notebook corresponds directly to the experimental setups reported in Chapter 4.
