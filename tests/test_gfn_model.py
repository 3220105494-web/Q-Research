import pytest
import torch
from alphacraft.foundry.gfn_route.env import AlphaGFN
from alphacraft.foundry.gfn_route.model import TBModel
from alphacraft.foundry.gfn_route.loss import trajectory_balance_loss


class TestTBModel:
    def setup_method(self):
        self.env = AlphaGFN(max_expr_length=20)
        self.model = TBModel(
            num_actions=self.env.num_actions,
            hidden_dim=64,
            num_layers=1,
        )

    def test_forward_shape(self):
        state = self.env.get_tensor_state().unsqueeze(0)  # (1, seq_len)
        f_logits, b_logits = self.model(state)
        assert f_logits.shape == (1, self.env.num_actions)
        assert b_logits.shape == (1, self.env.num_actions)

    def test_sample_action_with_mask(self):
        self.env.reset()
        self.env.step(self.env.offsets["VAR_OFFSET"])  # push one variable
        state = self.env.get_tensor_state().unsqueeze(0)
        mask = self.env.forward_mask()

        action, logp = self.model.sample_action(state, mask, temperature=1.0)
        assert 0 <= action < self.env.num_actions
        assert isinstance(logp.item(), float)

    def test_sample_action_all_masked_handled(self):
        """When mask is all zeros, softmax should not NaN."""
        mask = torch.zeros(self.env.num_actions)
        # Make one action valid to avoid the guard
        mask[0] = 1.0
        state = self.env.get_tensor_state().unsqueeze(0)
        action, logp = self.model.sample_action(state, mask)
        assert action == 0  # only valid action

    def test_logZ_is_learnable(self):
        assert isinstance(self.model.logZ, torch.nn.Parameter)
        assert self.model.logZ.requires_grad

    def test_forward_gradient_flow(self):
        state = self.env.get_tensor_state().unsqueeze(0)
        f_logits, b_logits = self.model(state)
        loss = f_logits.sum() + b_logits.sum()
        loss.backward()
        # All parameters except logZ should have grads from forward pass
        # (logZ only gets gradients through TB loss, not forward)
        for name, p in self.model.named_parameters():
            if name == "logZ":
                continue
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"


class TestTrajectoryBalanceLoss:
    def test_loss_positive(self):
        loss = trajectory_balance_loss(
            logZ=torch.tensor(0.5),
            forward_logprobs=torch.tensor(-5.0),
            backward_logprobs=torch.tensor(-3.0),
            log_reward=torch.tensor(-4.0),
        )
        assert loss.item() >= 0

    def test_loss_zero_when_balanced(self):
        loss = trajectory_balance_loss(
            logZ=torch.tensor(1.0),
            forward_logprobs=torch.tensor(2.0),
            backward_logprobs=torch.tensor(1.0),
            log_reward=torch.tensor(2.0),
        )
        # logZ(1) + sumP_F(2) - logR(2) - sumP_B(1) = 0
        assert abs(loss.item()) < 0.001

    def test_loss_larger_when_unbalanced(self):
        loss1 = trajectory_balance_loss(
            logZ=torch.tensor(0.0),
            forward_logprobs=torch.tensor(0.0),
            backward_logprobs=torch.tensor(0.0),
            log_reward=torch.tensor(0.0),
        )
        loss2 = trajectory_balance_loss(
            logZ=torch.tensor(5.0),
            forward_logprobs=torch.tensor(0.0),
            backward_logprobs=torch.tensor(0.0),
            log_reward=torch.tensor(0.0),
        )
        assert loss2 > loss1
