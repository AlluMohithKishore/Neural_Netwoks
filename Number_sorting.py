import torch
import torch.nn as nn
import torch.optim as optim

# Neural Network for image for 784 pixels since 28 mnist img

class ImageSorter(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),                   #28 x 28 = 4 pixels
            nn.Linear(784,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,10)
        )

        def forward(self,x):
            return self.model(x)

# Model 
model = ImageSorter()

loss = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(),lr=0.001)
