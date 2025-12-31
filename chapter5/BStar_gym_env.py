import numpy as np
from gymnasium import Env, spaces
from BStar_market_env import BStarMarketEnv
from reward_utils import MMBStar_reward_penalized

class BStarGymEnv(Env):

    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 adversary_model=None,
                 agent_A=None,
                 max_steps=200,
                 max_time=1.0,
                 inventory_bounds=(-500, 500),
                 zeta=0,
                 eta=0.01,
                 use_time_limit=False,
                 seed=None,
                 action_bounds=(0, 5)  # bid/ask offset bounds
                 ):
        super().__init__()

        self.max_steps = max_steps
        self.max_time = max_time
        self.use_time_limit = use_time_limit
        self.cur_step = 0
        self.zeta = zeta
        self.eta = eta
        self.max_inventory = inventory_bounds[1]

        self.prev_cash_A = 0.0
        self.prev_inventory_A = 0.0
        self.prev_price = 0.0
        self.prev_pnl_BStar = 0.0

        self.env = BStarMarketEnv(
            adversary_model=adversary_model,
            agent_A=agent_A,
            seed=seed,
            inventory_bounds=inventory_bounds
        )

        # Observation: [price, time, inventory_BStar, cash_BStar]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, inventory_bounds[0], -np.inf], dtype=np.float32),
            high=np.array([np.inf, 1.0, inventory_bounds[1], np.inf], dtype=np.float32),
            dtype=np.float32
        )
        
        # Normalized action space [-1, 1] for bid_offset, ask_offset, and omega
        self.raw_action_low = np.array([action_bounds[0], action_bounds[0], 0.0], dtype=np.float32)
        self.raw_action_high = np.array([action_bounds[1], action_bounds[1], 1.0], dtype=np.float32)

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # initial omega (will be overwritten by agent output)
        self.omega = 0.5

    def _rescale_action(self, action: np.ndarray) -> np.ndarray:
        return self.raw_action_low + (action + 1.0) * 0.5 * (self.raw_action_high - self.raw_action_low)

    def reset(self, seed=None, options=None):
        self.cur_step = 0
        state = self.env.reset()

        self.prev_cash_A = state['cash_A']
        self.prev_inventory_A = state['inventory_A']
        self.prev_price = state['price']
        self.prev_pnl_BStar = state['pnl_BStar']

        return self._obs_from_state(state), {}

    def step(self, action):
        # convert from normalized [-1,1] to real [bid, ask, omega]
        action = self._rescale_action(action)
        bid_offset, ask_offset, omega = float(action[0]), float(action[1]), float(action[2])
        self.omega = omega
        self.cur_step += 1

        # only pass bid and ask offsets to market environment
        state, total_arrivals = self.env.step_with_agent_B(
            np.array([bid_offset, ask_offset], dtype=np.float32)
        )

        # Compute A's PnL change
        pnl_prev_A = self.prev_cash_A + self.prev_inventory_A * self.prev_price
        pnl_curr_A = state['cash_A'] + state['inventory_A'] * state['price']
        pnl_diff_A = pnl_curr_A - pnl_prev_A

        self.prev_cash_A = state['cash_A']
        self.prev_inventory_A = state['inventory_A']
        self.prev_price = state['price']

        # Compute BStar's PnL change
        pnl_curr_BStar = state['pnl_BStar']
        pnl_diff_BStar = pnl_curr_BStar - self.prev_pnl_BStar
        self.prev_pnl_BStar = pnl_curr_BStar

        done = self.cur_step >= self.max_steps
        if self.use_time_limit:
            done = done or state['time'] >= self.max_time

        terminated = done
        truncated = False

        info = {
            "market_state": state,
            "total_arrivals": total_arrivals,
            "omega": omega
        }

        reward = MMBStar_reward_penalized(
            pnl_diff_BStar=pnl_diff_BStar,
            inventory_BStar=state['inventory_BStar'],
            pnl_diff_A=pnl_diff_A,
            inventory_A=state['inventory_A'],
            final=done,
            max_inventory=self.max_inventory,
            zeta=self.zeta,
            eta=self.eta,
            omega=omega
        )

        return self._obs_from_state(state), reward, terminated, truncated, info

    def _obs_from_state(self, state):
        return np.array([
            state['price'],
            state['time'],
            state['inventory_BStar'],
            state['cash_BStar']
        ], dtype=np.float32)

    def render(self, mode="human"):
        # display current market and agent BStar status
        print(
            f"[t={self.env.time:.3f}] "
            f"price={self.env.price:.2f} | "
            f"inv={self.env.inventory_BStar:.1f} | "
            f"cash={self.env.cash_BStar:.2f} | "
            f"pnl={self.env.pnl_BStar:.2f} | "
            f"omega={self.omega:.3f}"
        )

    def close(self):
        self.env.close()
