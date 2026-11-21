"""
The ConvLSTM model.
  - ConvLSTMCell: handles ONE page (time step)
  - FireConvLSTM: reads the 3 past pages, then predicts the next page
Run a quick shape test from the lstm folder:  python src/model.py
"""

import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels

        # padding keeps the grid at 32 x 32 after the convolution
        padding = kernel_size // 2

        # ONE convolution that computes everything we need:
        # 4 groups of sheets = forget gate, input gate, output gate, new info
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size,
            padding=padding,
        )

    def forward(self, x, h, c):
        # x: the current page (4 sheets)
        # h: short-term output from the previous page
        # c: long-term notes from the previous page

        # Put the page and the short-term output side by side (stack the sheets)
        combined = torch.cat([x, h], dim=1)

        # One convolution, then cut the result into 4 equal groups of sheets
        out = self.conv(combined)
        i, f, o, g = torch.chunk(out, 4, dim=1)

        i = torch.sigmoid(i)   # input gate  (0 to 1)
        f = torch.sigmoid(f)   # forget gate (0 to 1)
        o = torch.sigmoid(o)   # output gate (0 to 1)
        g = torch.tanh(g)      # new information (-1 to 1)

        # Update the long-term notes: keep part of the old, add part of the new
        c_next = f * c + i * g

        # New short-term output: show part of the updated notes
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class FireConvLSTM(nn.Module):
    """Reads the 3 past pages one by one, then predicts the next page."""

    def __init__(self, in_channels=4, hidden_channels=16):
        super().__init__()
        self.hidden_channels = hidden_channels

        # The cell that reads one page at a time
        self.cell = ConvLSTMCell(in_channels, hidden_channels)

        # Final layer: squeezes the notes (16 sheets) into 1 sheet = the prediction
        # kernel_size=1 means: look at each square alone (no neighbors needed here)
        self.head = nn.Conv2d(hidden_channels, 1, kernel_size=1)

    def forward(self, x):
        # x has shape (batch, pages, sheets, height, width)
        batch, pages, _, height, width = x.shape

        # Before the first page, the notes are empty (all zeros)
        h = torch.zeros(batch, self.hidden_channels, height, width, device=x.device)
        c = torch.zeros_like(h)

        # Read the pages in order; the notes are updated after each page
        for t in range(pages):
            h, c = self.cell(x[:, t], h, c)

        # Turn the final notes into one sheet of raw scores (one per square)
        return self.head(h)


if __name__ == "__main__":
    # Test 1: the cell alone
    cell = ConvLSTMCell(in_channels=4, hidden_channels=8)

    x = torch.zeros(2, 4, 32, 32)   # 2 examples, 4 sheets, 32 x 32
    h = torch.zeros(2, 8, 32, 32)   # empty short-term output
    c = torch.zeros(2, 8, 32, 32)   # empty long-term notes

    h_next, c_next = cell(x, h, c)
    print("Cell -> h_next shape:", h_next.shape)   # expected: (2, 8, 32, 32)
    print("Cell -> c_next shape:", c_next.shape)   # expected: (2, 8, 32, 32)

    # Test 2: the full model
    model = FireConvLSTM()
    x = torch.rand(2, 3, 4, 32, 32)   # 2 examples, 3 pages, 4 sheets, 32 x 32
    scores = model(x)
    print("Model -> output shape:", scores.shape)   # expected: (2, 1, 32, 32)

    probs = torch.sigmoid(scores)   # raw scores -> probabilities between 0 and 1
    print("Probabilities between", probs.min().item(), "and", probs.max().item())

    n_params = sum(p.numel() for p in model.parameters())
    print("Number of parameters:", n_params)  