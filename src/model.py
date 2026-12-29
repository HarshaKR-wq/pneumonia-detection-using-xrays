import torch
import torch.nn as nn

class PneumoniaCNN(nn.Module):
  def __init__(self):
      super().__init__()

      self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
      self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
      self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
      self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
      self.relu = nn.ReLU()
      self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
      self.flatten = nn.Flatten()
      self.fc1 = nn.Linear(256 * 14 * 14, 128)
      self.dropout = nn.Dropout(0.5)
      self.fc2 = nn.Linear(128, 1)

  def forward(self, x):
      x = self.relu(self.conv1(x))
      x = self.pool(x)
      x = self.relu(self.conv2(x))
      x = self.pool(x)
      x = self.relu(self.conv3(x))
      x = self.pool(x)
      x = self.relu(self.conv4(x))
      x = self.pool(x)
      x = self.flatten(x)
      x = self.relu(self.fc1(x))
      x = self.dropout(x)
      x = self.fc2(x)

      return x