"""EnvWrapper — translates GAN token sequences to expression strings.

Shares the action space definition with the GFN environment.
"""

from alphacraft.expression.function_lib import BUILTIN_FUNCTIONS, BUILTIN_VARIABLES


class EnvWrapper:
    """Lightweight token→expression decoder for the GAN route."""

    def __init__(self):
        actions: list[str] = ["BEG"]

        for v in sorted(BUILTIN_VARIABLES):
            actions.append(f"VAR:{v}")
        self.var_start = 1
        self.var_end = len(actions)

        self.func_names = sorted(BUILTIN_FUNCTIONS.keys())
        self.func_start = len(actions)
        for name in self.func_names:
            actions.append(name)
        self.func_end = len(actions)

        self.const_start = len(actions)
        for c in [1, 2, 3, 5, 10, 20, 60, 120, 252]:
            actions.append(f"NUM:{c}")
        self.const_end = len(actions)

        self.sep_idx = len(actions)
        actions.append("SEP")

        self.actions = actions
        self.num_actions = len(actions)
        self.arity = {name: len(BUILTIN_FUNCTIONS[name].arg_types)
                      for name in self.func_names}

    def decode(self, token_ids: list[int]) -> str:
        """Decode a token sequence to an expression string."""
        rpn: list[str] = []
        reached_sep = False
        for idx in token_ids:
            if idx == 0:  # BEG — skip
                continue
            if idx == self.sep_idx:
                reached_sep = True
                break
            if idx >= self.num_actions:
                return "INVALID"  # Unknown token — reject

            token = self.actions[idx]
            if token.startswith("VAR:"):
                rpn.append(token[4:])
            elif token.startswith("NUM:"):
                rpn.append(token[4:])
            elif token in self.arity:
                arity = self.arity[token]
                if len(rpn) < arity:
                    return "INVALID"
                args = [rpn.pop() for _ in range(arity)]
                args.reverse()
                rpn.append(f"{token}({', '.join(args)})")
            else:
                return "INVALID"

        if not reached_sep:
            return "INVALID"
        return rpn[0] if len(rpn) == 1 else "INVALID"

    def get_vocab_size(self) -> int:
        return self.num_actions
