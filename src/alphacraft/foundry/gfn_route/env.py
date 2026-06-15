"""AlphaGFN — expression-building environment for GFlowNet factor discovery.

Uses a Reverse Polish Notation (RPN) stack machine to incrementally
construct valid factor expressions. At each step the GFN chooses a
token (operator, variable, constant, or SEP) until the expression
is complete.
"""

import logging
from typing import Dict, Optional

import torch
from torch import Tensor

from alphacraft.expression.function_lib import BUILTIN_FUNCTIONS, BUILTIN_VARIABLES

logger = logging.getLogger(__name__)

__all__ = ["AlphaGFN", "build_action_space"]


# ---------------------------------------------------------------------------
# Action-space builder
# ---------------------------------------------------------------------------

def build_action_space() -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Build the GFN action space from the function library.

    Returns (action_list, arity_map, arg_type_map).
    """
    actions: list[str] = ["BEG"]

    # Variable tokens
    var_start = len(actions)
    for v in sorted(BUILTIN_VARIABLES):
        actions.append(f"VAR:{v}")

    # Function (operator) tokens
    func_start = len(actions)
    arity: dict[str, int] = {}
    arg_types: dict[str, int] = {}  # 0=any, 1=expression, 2=number
    for name in sorted(BUILTIN_FUNCTIONS.keys()):
        actions.append(name)
        arity[name] = len(BUILTIN_FUNCTIONS[name].arg_types)

    # Constant tokens (discrete bins)
    const_start = len(actions)
    for c in [1, 2, 3, 5, 10, 20, 60, 120, 252]:
        actions.append(f"NUM:{c}")

    # SEP (end-of-expression)
    sep_idx = len(actions)
    actions.append("SEP")

    return actions, {
        "BEG": 0, "VAR_OFFSET": var_start, "FUNC_OFFSET": func_start,
        "CONST_OFFSET": const_start, "SEP": sep_idx,
    }, arity


# ---------------------------------------------------------------------------
# AlphaGFN environment
# ---------------------------------------------------------------------------

class AlphaGFN:
    """GFlowNet environment for alpha factor expression generation.

    Maintains an operand stack and a token sequence. A valid expression
    ends when SEP is chosen and the stack contains exactly one value.
    """

    def __init__(
        self,
        max_expr_length: int = 30,
        device: str = "cpu",
    ):
        actions, offsets, arity_map = build_action_space()

        self.action_space: list[str] = actions
        self.num_actions: int = len(actions)
        self.offsets: dict[str, int] = offsets
        self.arity: dict[str, int] = arity_map
        self.max_expr_length: int = max_expr_length
        self._device = device

        # Stack: list of ints (how many operands each pending function needs)
        self.stack: list[int] = []
        self.state: list[int] = []  # token sequence (integer-encoded)
        self._expr_str: Optional[str] = None

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset for a new trajectory."""
        self.stack = []
        self.state = [self.offsets["BEG"]]
        self._expr_str = None

    def get_tensor_state(self) -> Tensor:
        """Return padded index tensor for the current token sequence."""
        seq = self.state[1:]  # drop BEG
        if len(seq) == 0:
            seq = [self.offsets["SEP"]]
        tensor = torch.tensor(seq, dtype=torch.long, device=self._device)
        padded = torch.nn.functional.pad(
            tensor,
            (0, self.max_expr_length - len(seq)),
            mode="constant",
            value=0,
        )
        return padded

    @property
    def expr_string(self) -> Optional[str]:
        """Cached expression string from the last completed trajectory."""
        return self._expr_str

    # ------------------------------------------------------------------
    # Action helpers
    # ------------------------------------------------------------------

    def action_to_token(self, action: int) -> str:
        if 0 <= action < self.num_actions:
            return self.action_space[action]
        raise IndexError(f"Action {action} out of range [0, {self.num_actions})")

    def step(self, action: int) -> tuple[int, bool]:
        """Execute one action. Returns (reward, done).

        Reward is 0 during construction; final reward from IC.
        """
        token = self.action_to_token(action)

        if token == "SEP":
            if len(self.stack) == 1 and self.stack[0] == 0:
                self.state.append(action)
                self._expr_str = self._decode_expression()
                return 0, True
            return -1, False  # Invalid termination

        if token.startswith("VAR:"):
            self.state.append(action)
            self.stack.append(0)  # 0 = this value is "complete"
            return 0, False

        if token.startswith("NUM:"):
            self.state.append(action)
            self.stack.append(0)
            return 0, False

        # Function token
        if token in self.arity:
            arity = self.arity[token]
            self.state.append(action)
            # Replace the top `arity` completed operands with one pending func
            needed = arity
            popped = 0
            while popped < needed and self.stack and self.stack[-1] == 0:
                self.stack.pop()
                popped += 1
            if popped < needed:
                return -1, False  # Not enough operands
            self.stack.append(0)  # Function result is a completed value
            return 0, False

        return -1, False

    def forward_mask(self) -> Tensor:
        """Mask of valid next actions (1 = allowed)."""
        mask = torch.zeros(self.num_actions, device=self._device)

        # SEP valid when stack has exactly one completed value
        if len(self.stack) == 1 and self.stack[-1] == 0:
            mask[self.offsets["SEP"]] = 1.0

        # Variables and constants always valid (with length constraint)
        if len(self.state) < self.max_expr_length:
            # Only allow enough operands on stack to complete
            needed = sum(1 for v in self.stack if v > 0) or 0
            mask[self.offsets["VAR_OFFSET"]:self.offsets["FUNC_OFFSET"]] = 1.0
            mask[self.offsets["CONST_OFFSET"]:self.offsets["SEP"]] = 1.0
            # Functions only valid if stack has operands for them
            for i, name in enumerate(sorted(self.arity.keys())):
                idx = self.offsets["FUNC_OFFSET"] + i
                if idx < self.num_actions:
                    mask[idx] = 1.0 if len([v for v in self.stack if v == 0]) >= self.arity[name] else 0.0

        return mask

    # ------------------------------------------------------------------
    # Expression decoding
    # ------------------------------------------------------------------

    def _decode_expression(self) -> str:
        """Reconstruct the expression string from token sequence."""
        rpn: list[str] = []
        for idx in self.state[1:]:
            token = self.action_space[idx]
            if token == "SEP":
                break
            if token.startswith("VAR:"):
                rpn.append(token[4:])
            elif token.startswith("NUM:"):
                rpn.append(token[4:])
            else:
                # Function: pop args, build call
                arity = self.arity.get(token, 1)
                if len(rpn) < arity:
                    return "INVALID"
                args = [rpn.pop() for _ in range(arity)]
                args.reverse()
                rpn.append(f"{token}({', '.join(args)})")
        return rpn[0] if rpn else "INVALID"

    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------

    @property
    def device(self) -> str:
        return self._device
