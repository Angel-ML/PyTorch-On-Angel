import argparse
import torch


class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.saved = torch.empty(0)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value

    @torch.jit.export
    def stash(self, value: torch.Tensor) -> torch.Tensor:
        self.saved = value
        return value.clone()

    @torch.jit.export
    def peek(self) -> torch.Tensor:
        return self.saved

    @torch.jit.export
    def squared_sum(self, value: torch.Tensor) -> torch.Tensor:
        return (value * value).sum()

    @torch.jit.export
    def transpose(self, value: torch.Tensor) -> torch.Tensor:
        return value.transpose(0, 1)

    @torch.jit.export
    def tensor_list(self, value: torch.Tensor):
        return [value, value]

    @torch.jit.export
    def clear(self) -> torch.Tensor:
        self.saved = torch.empty(0)
        return self.saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a tensor-alias JNI test fixture")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.jit.script(Identity()).save(args.output)
