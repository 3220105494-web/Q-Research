import pytest
from alphacraft.foundry.gfn_route.env import AlphaGFN, build_action_space


class TestAlphaGFNEnv:
    def setup_method(self):
        self.env = AlphaGFN(max_expr_length=30)

    def test_build_action_space(self):
        actions, offsets, arity = build_action_space()
        assert len(actions) > 50  # 50+ functions + variables + constants + SEP
        assert "SEP" in actions
        assert offsets["BEG"] == 0
        assert offsets["SEP"] == len(actions) - 1

    def test_reset(self):
        self.env.reset()
        assert len(self.env.state) == 1  # just BEG
        assert self.env.state[0] == 0

    def test_step_variable(self):
        self.env.reset()
        var_offset = self.env.offsets["VAR_OFFSET"]
        reward, done = self.env.step(var_offset)  # first variable
        assert reward == 0
        assert not done
        assert len(self.env.stack) == 1
        assert self.env.stack[-1] == 0  # completed value

    def test_step_sep_invalid_when_empty(self):
        self.env.reset()
        sep_idx = self.env.offsets["SEP"]
        reward, done = self.env.step(sep_idx)
        assert reward == -1  # can't terminate with empty stack
        assert not done

    def test_step_sep_valid_after_variable(self):
        self.env.reset()
        var_offset = self.env.offsets["VAR_OFFSET"]
        sep_idx = self.env.offsets["SEP"]
        self.env.step(var_offset)
        reward, done = self.env.step(sep_idx)
        assert reward == 0
        assert done

    def test_step_function_with_operands(self):
        self.env.reset()
        offsets = self.env.offsets
        # Push two variables
        self.env.step(offsets["VAR_OFFSET"])
        self.env.step(offsets["VAR_OFFSET"] + 1)
        # Find "add" function index
        add_idx = None
        for i, name in enumerate(sorted(self.env.arity.keys())):
            if name == "add":
                add_idx = offsets["FUNC_OFFSET"] + i
                break
        if add_idx:
            reward, done = self.env.step(add_idx)
            assert reward == 0
            assert not done
            assert len(self.env.stack) == 1  # one result

    def test_expression_decoding_simple(self):
        self.env.reset()
        offsets = self.env.offsets
        self.env.step(offsets["VAR_OFFSET"])  # first variable (alphabetical)
        self.env.step(offsets["SEP"])
        expr = self.env.expr_string
        assert expr is not None
        assert expr != "INVALID"
        assert len(expr) > 0

    def test_expression_decoding_function(self):
        self.env.reset()
        offsets = self.env.offsets
        # Push close, then 20, then ts_mean
        self.env.step(offsets["VAR_OFFSET"])       # close
        self.env.step(offsets["CONST_OFFSET"] + 3)  # 20 (4th constant)
        # Find ts_mean
        for i, name in enumerate(sorted(self.env.arity.keys())):
            if name == "ts_mean":
                ts_mean_idx = offsets["FUNC_OFFSET"] + i
                self.env.step(ts_mean_idx)
                break
        self.env.step(offsets["SEP"])
        expr = self.env.expr_string
        assert expr is not None
        assert "ts_mean" in expr

    def test_forward_mask_allows_valid_actions(self):
        self.env.reset()
        offsets = self.env.offsets
        self.env.step(offsets["VAR_OFFSET"])
        mask = self.env.forward_mask()
        # SEP should be valid (one completed operand on stack)
        assert mask[offsets["SEP"]] == 1.0

    def test_forward_mask_blocks_sep_on_empty(self):
        self.env.reset()
        mask = self.env.forward_mask()
        assert mask[self.env.offsets["SEP"]] == 0.0

    def test_invalid_expression_detected(self):
        self.env.reset()
        offsets = self.env.offsets
        # Try to use a 2-arg function with only 1 operand
        self.env.step(offsets["VAR_OFFSET"])  # close
        for i, name in enumerate(sorted(self.env.arity.keys())):
            if name == "ts_corr":  # needs 3 args
                ts_corr_idx = offsets["FUNC_OFFSET"] + i
                reward, done = self.env.step(ts_corr_idx)
                assert reward == -1  # invalid
                break

    def test_get_tensor_state(self):
        self.env.reset()
        self.env.step(self.env.offsets["VAR_OFFSET"])
        state = self.env.get_tensor_state()
        assert state.dim() == 1
        assert len(state) == self.env.max_expr_length
