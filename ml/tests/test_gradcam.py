import unittest

import numpy as np
import torch
import torch.nn as nn

from ml.src.gradcam import GradCAM


class MetadataImageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, kernel_size=1, bias=False)
        self.classifier = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.conv.weight.fill_(1)
            self.classifier.weight.copy_(torch.eye(2))

    def forward(self, image, input_ids, attention_mask):
        features = self.conv(image)
        pooled = features.mean(dim=(2, 3))
        metadata = (input_ids[:, :1] * attention_mask[:, :1]).float()
        return self.classifier(pooled) + metadata


class GradCAMTests(unittest.TestCase):
    def test_generate_uses_metadata_inputs_and_returns_normalized_heatmap(self):
        model = MetadataImageModel()
        gradcam = GradCAM(model, model.conv)
        try:
            heatmap = gradcam.generate(
                torch.rand(1, 3, 8, 8),
                class_idx=0,
                model_args=(torch.ones(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.long)),
            )
        finally:
            gradcam.close()

        self.assertEqual(heatmap.shape, (256, 256))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreater(float(heatmap.max()), 0)
        self.assertGreaterEqual(float(heatmap.min()), 0)
        self.assertLessEqual(float(heatmap.max()), 1)


if __name__ == "__main__":
    unittest.main()
