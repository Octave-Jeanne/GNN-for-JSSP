from torch import nn

class Policy_fit_loss(nn.Module):
    def __init__(self, target_agent, firing_mse_waiting_mse_importance):
        super().__init__()
        self.mse = nn.MSELoss()
        self.target_agent = target_agent
        self.firing_mse_waiting_mse_importance = firing_mse_waiting_mse_importance

    def forward(self, agent, system):
        average_firing_mse = 0
        average_waiting_mse = 0
        step_count = 0

        while (not system.in_final_state()):
            step_count += 1
            soft_firing_sequence, waiting_time, _ = agent(system.state_graph)
            target_soft_firing_sequence, target_waiting_time, target_hard_firing_sequence = self.target_agent(system.state_graph)

            average_firing_mse += self.mse(soft_firing_sequence, target_soft_firing_sequence.float())
            average_waiting_mse += self.mse(waiting_time, target_waiting_time.unsqueeze(0).float())
            system.update(target_hard_firing_sequence, target_waiting_time)

        loss = average_firing_mse*self.firing_mse_waiting_mse_importance + average_waiting_mse*(1 - self.firing_mse_waiting_mse_importance)
        return {'loss' : loss,
                'average_firing_mse' : average_firing_mse,
                'average_waiting_mse' : average_waiting_mse}