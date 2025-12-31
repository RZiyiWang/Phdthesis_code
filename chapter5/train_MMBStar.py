import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from ICAIF_code.BStar_gym_env import BStarGymEnv
from ICAIF_code.CustomBStarPolicy import CustomBStarPolicy

# === Training and evaluation environment ===
def make_train_env(n_envs=4, seed=42, adversary_model_path=None, agent_A_path=None):
    """
    Create a vectorized training environment with monitoring and normalization.
    """
    def _make_env():
        return Monitor(BStarGymEnv(adversary_model=adversary_model_path,
                                   agent_A=agent_A_path))
    envs = DummyVecEnv([_make_env for _ in range(n_envs)])
    envs.seed(seed)
    return VecNormalize(envs, norm_obs=True, norm_reward=True)

def make_eval_env(n_envs=1, seed=42, adversary_model_path=None, agent_A_path=None):
    """
    Create a vectorized evaluation environment, normally with a single copy.
    """
    def _make_env():
        return Monitor(BStarGymEnv(adversary_model=adversary_model_path,
                                   agent_A=agent_A_path))
    envs = DummyVecEnv([_make_env for _ in range(n_envs)])
    envs.seed(seed)
    return VecNormalize(envs, norm_obs=True, norm_reward=True)

# === Logging callback for market and reward data ===
class MarketLoggingCallback(BaseCallback):
    def __init__(self, reward_log, market_log, console_log, verbose=0, print_freq=1000):
        super().__init__(verbose)
        self.reward_log = reward_log
        self.market_log = market_log
        self.console_log = console_log
        self.timestep = 0
        self.print_freq = print_freq

    def _on_step(self) -> bool:
        """
        Called at each environment step; logs reward and market state for env index 0.
        """
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        for i, info in enumerate(infos):
            if i != 0:
                continue

            state = info.get("market_state", {})
            total_arrivals = info.get("total_arrivals", 0)
            omega = info.get("omega", 0.5)

            # Write reward to CSV
            self.reward_log.write(f"{self.timestep}_env0,{rewards[i]:.6f}\n")
            # Write market state + omega to CSV
            self.market_log.write(
                f"{self.timestep}_env0," +
                ",".join(str(state.get(k, 0.0)) for k in [
                    "price", "time", "lam", "volatility",
                    "inventory_BStar", "cash_BStar", "pnl_BStar",
                    "bid_price_BStar", "ask_price_BStar",
                    "bid_fill_BStar", "ask_fill_BStar"
                ]) +
                f",{total_arrivals},{omega:.6f}\n"
            )

            # Print a human-readable line to console and console log
            line_prefix = f"timestep={self.timestep}_env0 | "
            line = (
                f"price={state.get('price', 0.0):.2f} | time={state.get('time', 0.0):.3f} | "
                f"lam={state.get('lam', 0.0):.1f} | volatility={state.get('volatility', 0.0):.2f} | "
                f"inventory={state.get('inventory_BStar', 0.0)} | cash={state.get('cash_BStar', 0.0):.2f} | "
                f"pnl={state.get('pnl_BStar', 0.0):.2f} | bid={state.get('bid_price_BStar', 0.0):.2f} | "
                f"ask={state.get('ask_price_BStar', 0.0):.2f} | bid_fill={state.get('bid_fill_BStar', 0.0)} | "
                f"ask_fill={state.get('ask_fill_BStar', 0.0)} | omega={omega:.3f} | total_arrivals={total_arrivals}"
            )
            print(line)
            self.console_log.write(line_prefix + line + "\n")
            self.timestep += 1
        return True

# === Main training function ===
def run_training(
    project_name: str,
    run_type: str,
    train_steps: int,
    train_total: int,
    load_path: str = None,
    adversary_model_path: str = None,
    agent_A_path: str = None,
    seed: int = 123,
    eval_freq: int = 6400,
    n_envs: int = 4,
    print_freq: int = 1000
):
    continue_training = (run_type == "continue")

    model_name = f"{project_name}_{run_type}{train_steps}_total{train_total}"
    
    # Prepare directories for model checkpoints, logs, and TensorBoard
    base_dir = os.path.join("Train_MMBStar", project_name)
    model_dir = os.path.join(base_dir, "models")
    log_dir = os.path.join(base_dir, "logs", model_name)
    tb_dir = os.path.join(base_dir, "tensorboard", project_name)

    for d in (model_dir, log_dir, tb_dir):
        os.makedirs(d, exist_ok=True)

    # Open CSV log files
    reward_log = open(os.path.join(log_dir, "reward_log.csv"), "w")
    market_log = open(os.path.join(log_dir, "market_log.csv"), "w")
    console_log = open(os.path.join(log_dir, "market_log_console.txt"), "w")

    reward_log.write("timestep,reward\n")
    market_log.write("timestep," + ",".join([
        "price", "time", "lam", "volatility",
        "inventory_BStar", "cash_BStar", "pnl_BStar",
        "bid_price_BStar", "ask_price_BStar",
        "bid_fill_BStar", "ask_fill_BStar",
        "total_arrivals", "omega"
    ]) + "\n")

    # Instantiate train and eval environments
    train_env = make_train_env(n_envs=n_envs, seed=seed,
                               adversary_model_path=adversary_model_path,
                               agent_A_path=agent_A_path)
    eval_env = make_eval_env(n_envs=1, seed=seed,
                             adversary_model_path=adversary_model_path,
                             agent_A_path=agent_A_path)

    # Prepare evaluation and logging callbacks
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(model_dir, f"best_{model_name}"),
        log_path=os.path.join(log_dir, "eval"),
        eval_freq=eval_freq,
        n_eval_episodes=4,
        deterministic=True,
        verbose=1
    )
    logging_cb = MarketLoggingCallback(reward_log, market_log, console_log,
                                       print_freq=print_freq)

    # Load existing model or create a new one
    model_path = os.path.join(model_dir, f"{model_name}.zip")
    if continue_training and load_path and os.path.exists(load_path):
        print(f"[INFO] Loading existing model from {load_path}")
        model = PPO.load(load_path, env=train_env, seed=seed)
    else:
        print("[INFO] Creating new PPO model")
        model = PPO(
            policy=CustomBStarPolicy,
            env=train_env,
            seed=seed,
            verbose=1,
            learning_rate=1e-4,
            n_steps=2048, 
            batch_size=64, 
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.02,
            vf_coef=0.7,
            tensorboard_log=tb_dir,
        )
    
    print("[CHECK] Trainable parameters in policy:")
    for name, param in model.policy.named_parameters():
        if param.requires_grad:
            print(f"  - {name} | shape={param.shape}")

    # Train the model
    print(f"[INFO] Training {model_name} for {train_steps} steps...")
    model.learn(
        total_timesteps=train_steps,
        callback=[eval_cb, logging_cb],
        reset_num_timesteps=not continue_training
    )

    # Save the trained model and close logs
    model.save(model_path)
    print(f"[INFO] Model saved to {model_path}")

    reward_log.close()
    market_log.close()
    console_log.close()

