# Regression test: RT-DETRv2 discrete deformable sampling must clamp x against
# width-1 and y against height-1 independently. The old clamp(0, h-1) applied to
# both axes silently sampled the wrong location for wide images and raised an
# IndexError for tall images.

import unittest

import torch


def _sample(sampling_grid_l, w, h, value_l):
    """Minimal reproduction of the discrete branch in multi_scale_deformable_attention."""
    sampling_coord = (sampling_grid_l * torch.tensor([[w, h]]) + 0.5).to(torch.int64)
    sampling_coord[..., 0] = sampling_coord[..., 0].clamp(0, w - 1)
    sampling_coord[..., 1] = sampling_coord[..., 1].clamp(0, h - 1)
    x, y = sampling_coord[..., 0], sampling_coord[..., 1]
    return value_l[0, 0, y[0, 0], x[0, 0]].item()


class TestDiscreteSamplingClamp(unittest.TestCase):
    def test_wide_image_samples_correct_x(self):
        # h=4, w=10: x=0.9 -> 9 (valid), y=0.5 -> 2; value at [2,9] = 29
        grid = torch.tensor([[[0.9, 0.5]]])
        value = torch.arange(40).reshape(1, 1, 4, 10)
        self.assertEqual(_sample(grid, 10, 4, value), 29.0)

    def test_tall_image_no_out_of_bounds(self):
        # h=10, w=4: x=0.95 -> 4 (out of range, must clamp to 3), y=0.1 -> 1
        grid = torch.tensor([[[0.95, 0.1]]])
        value = torch.arange(40).reshape(1, 1, 10, 4)
        self.assertEqual(_sample(grid, 4, 10, value), 7.0)


if __name__ == "__main__":
    unittest.main()
