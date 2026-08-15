"""
portfolio_rl — Risk-Aware RL Portfolio Optimization with CVaR control.

Modules
-------
data        : Download and process market data.
metrics     : Financial metrics (returns, risk, CVaR).
benchmarks  : Classical allocation strategies.
env         : Gymnasium environment for the RL MDP.
agents      : RL agent wrappers (PPO primary; SAC optional later).
evaluation  : Walk-forward validation and reporting.
portfolio   : Shared simple-return accounting and transaction costs.
"""

__version__ = "0.1.0"
