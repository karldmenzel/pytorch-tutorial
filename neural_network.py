import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):

    # Define the layers here
    def __init__(self):
        super().__init__()

        # Start: batch x 32 x 32 x 3

        # In Channels - 3 because colored image (RGB)
        # Out Channels - 6 because that's how many filters we apply to the image
        # Kernel size is convolution window size
        self.conv1 = nn.Conv2d(3, 6, 5)

        # 32 - 5 = 28

        # Next: batch x 28 x 28 x 6

        # For every two by two grid only take the largest value
        self.pool = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        # Output: vector size 10

    # Given x, connect the layers
    # Advanced layers: prehooks, gradient
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
