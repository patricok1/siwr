import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


class Config:
    DT = 1.0
    T = 300

    PROCESS_NOISE_STD = 0.1
    OBSERVATION_NOISE_STD = 0.5

    KF_Q_SCALE = 0.1
    KF_R_SCALE = 0.5

    STATE_DIM = 4
    OBSERVATION_DIM = 2

    HIDDEN_SIZE = 64

    LEARNING_RATE = 1e-3
    EPOCHS = 300

    RANDOM_SEED = 42

    INITIAL_STATE = np.array([0.0, 0.0, 1.0, 0.5])


class RobotSimulator:

    def __init__(
        self,
        dt,
        process_noise_std,
        observation_noise_std
    ):
        self.dt = dt
        self.process_noise_std = process_noise_std
        self.observation_noise_std = observation_noise_std

    def dynamics(self, state):
        x, y, vx, vy = state

        return np.array([
            x + vx * self.dt + 0.1 * np.sin(x / 5),
            y + vy * self.dt + 0.1 * np.cos(y / 5),
            vx,
            vy
        ])

    @staticmethod
    def observe(state):
        return state[:2]

    def generate(self, length, initial_state):

        states = np.zeros((length, 4))
        observations = np.zeros((length, 2))

        states[0] = initial_state

        for t in range(1, length):

            process_noise = np.random.normal(
                0,
                self.process_noise_std,
                4
            )

            states[t] = (
                self.dynamics(states[t - 1])
                + process_noise
            )

        for t in range(length):

            observation_noise = np.random.normal(
                0,
                self.observation_noise_std,
                2
            )

            observations[t] = (
                self.observe(states[t])
                + observation_noise
            )

        return states, observations


class KalmanFilter:

    def __init__(
        self,
        initial_state,
        initial_covariance,
        transition_matrix,
        observation_matrix,
        process_covariance,
        observation_covariance
    ):
        self.x = initial_state.copy()
        self.P = initial_covariance.copy()

        self.F = transition_matrix
        self.H = observation_matrix

        self.Q = process_covariance
        self.R = observation_covariance

    def predict(self):

        self.x = self.F @ self.x

        self.P = (
            self.F @ self.P @ self.F.T
            + self.Q
        )

    def update(self, measurement):

        innovation = (
            measurement
            - self.H @ self.x
        )

        S = (
            self.H @ self.P @ self.H.T
            + self.R
        )

        K = (
            self.P
            @ self.H.T
            @ np.linalg.inv(S)
        )

        self.x = self.x + K @ innovation

        self.P = (
            np.eye(self.P.shape[0])
            - K @ self.H
        ) @ self.P

    def step(self, measurement):

        self.predict()
        self.update(measurement)

        return self.x.copy()


class KalmanNetLite(nn.Module):

    def __init__(
        self,
        observation_dim,
        state_dim,
        hidden_size
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=observation_dim,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, state_dim)
        )

    def forward(self, observations):

        hidden, _ = self.gru(observations)

        return self.regressor(hidden)


class KalmanNetTrainer:

    def __init__(
        self,
        model,
        learning_rate
    ):
        self.model = model

        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

        self.criterion = nn.MSELoss()

    def train(
        self,
        observations,
        targets,
        epochs
    ):

        print("Training KalmanNet...\n")

        for epoch in range(epochs):

            self.optimizer.zero_grad()

            prediction = self.model(
                observations
            )

            loss = self.criterion(
                prediction,
                targets
            )

            loss.backward()

            self.optimizer.step()

            if epoch % 25 == 0:
                print(
                    f"Epoch {epoch:3d} | Loss = {loss.item():.6f}"
                )

        print("\nTraining finished.")

    def predict(self, observations):

        with torch.no_grad():

            return (
                self.model(observations)
                .squeeze(0)
                .numpy()
            )


def create_kalman_filter(config):

    transition_matrix = np.array([
        [1, 0, config.DT, 0],
        [0, 1, 0, config.DT],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    observation_matrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])

    initial_covariance = np.eye(
        config.STATE_DIM
    )

    process_covariance = (
        config.KF_Q_SCALE
        * np.eye(config.STATE_DIM)
    )

    observation_covariance = (
        config.KF_R_SCALE
        * np.eye(config.OBSERVATION_DIM)
    )

    return KalmanFilter(
        initial_state=np.zeros(
            config.STATE_DIM
        ),
        initial_covariance=initial_covariance,
        transition_matrix=transition_matrix,
        observation_matrix=observation_matrix,
        process_covariance=process_covariance,
        observation_covariance=observation_covariance
    )


def run_kalman_filter(
    kalman_filter,
    observations
):

    estimates = []

    for observation in observations:

        estimate = kalman_filter.step(
            observation
        )

        estimates.append(
            estimate
        )

    return np.array(estimates)


def save_results(
    kf_mse,
    kn_mse
):

    with open(
        "results.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "KalmanNet Project Results\n"
        )

        file.write(
            "========================\n\n"
        )

        file.write(
            f"Kalman Filter MSE : {kf_mse:.6f}\n"
        )

        file.write(
            f"KalmanNet MSE     : {kn_mse:.6f}\n"
        )


def plot_trajectory(
    states,
    observations,
    kf_estimates,
    kn_estimates
):

    plt.figure(
        figsize=(10, 7)
    )

    plt.plot(
        states[:, 0],
        states[:, 1],
        linewidth=3,
        label="Ground Truth"
    )

    plt.scatter(
        observations[:, 0],
        observations[:, 1],
        s=8,
        alpha=0.3,
        label="Observations"
    )

    plt.plot(
        kf_estimates[:, 0],
        kf_estimates[:, 1],
        label="Kalman Filter"
    )

    plt.plot(
        kn_estimates[:, 0],
        kn_estimates[:, 1],
        label="KalmanNet"
    )

    plt.title(
        "Kalman Filter vs KalmanNet"
    )

    plt.xlabel("X")
    plt.ylabel("Y")

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "trajectory_comparison.png",
        dpi=300
    )

    plt.show()


def plot_errors(
    kf_mse,
    kn_mse
):

    plt.figure(
        figsize=(6, 5)
    )

    plt.bar(
        [
            "Kalman Filter",
            "KalmanNet"
        ],
        [
            kf_mse,
            kn_mse
        ]
    )

    plt.ylabel("MSE")

    plt.title(
        "Estimation Error Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        "mse_comparison.png",
        dpi=300
    )

    plt.show()


def main():

    np.random.seed(
        Config.RANDOM_SEED
    )

    torch.manual_seed(
        Config.RANDOM_SEED
    )

    simulator = RobotSimulator(
        dt=Config.DT,
        process_noise_std=Config.PROCESS_NOISE_STD,
        observation_noise_std=Config.OBSERVATION_NOISE_STD
    )

    true_states, observations = (
        simulator.generate(
            length=Config.T,
            initial_state=Config.INITIAL_STATE
        )
    )

    kalman_filter = (
        create_kalman_filter(
            Config
        )
    )

    kf_estimates = (
        run_kalman_filter(
            kalman_filter,
            observations
        )
    )

    model = KalmanNetLite(
        observation_dim=Config.OBSERVATION_DIM,
        state_dim=Config.STATE_DIM,
        hidden_size=Config.HIDDEN_SIZE
    )

    trainer = KalmanNetTrainer(
        model=model,
        learning_rate=Config.LEARNING_RATE
    )

    observation_tensor = (
        torch.tensor(
            observations,
            dtype=torch.float32
        )
        .unsqueeze(0)
    )

    target_tensor = (
        torch.tensor(
            true_states,
            dtype=torch.float32
        )
        .unsqueeze(0)
    )

    trainer.train(
        observations=observation_tensor,
        targets=target_tensor,
        epochs=Config.EPOCHS
    )

    kalmannet_estimates = (
        trainer.predict(
            observation_tensor
        )
    )

    kf_mse = np.mean(
        (
            kf_estimates
            - true_states
        ) ** 2
    )

    kn_mse = np.mean(
        (
            kalmannet_estimates
            - true_states
        ) ** 2
    )

    print("\n====================")
    print("RESULTS")
    print("====================")
    print(
        f"Kalman Filter MSE : {kf_mse:.6f}"
    )
    print(
        f"KalmanNet MSE     : {kn_mse:.6f}"
    )

    save_results(
        kf_mse,
        kn_mse
    )

    plot_trajectory(
        true_states,
        observations,
        kf_estimates,
        kalmannet_estimates
    )

    plot_errors(
        kf_mse,
        kn_mse
    )

    print("\nGenerated files:")
    print(
        " - trajectory_comparison.png"
    )
    print(
        " - mse_comparison.png"
    )
    print(
        " - results.txt"
    )


if __name__ == "__main__":
    main()