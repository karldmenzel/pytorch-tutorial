import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.optim as optim
from neural_network import Net

PATH = './cifar_net.pth'
BATCH_SIZE = 4

transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize(  # Normalize the data
         (0.5, 0.5, 0.5),  # Mean
         (0.5, 0.5, 0.5))])  # Variance

def train():

    print('Starting training.')

    #### DATA SETUP

    # Download and install some training data (CIFAR10 is a bunch of images)
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)

    # Memory loader (since dataset can't fit into memory)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE,
                                              shuffle=True, num_workers=2)

    #### NEURAL NETWORK
    net = Net()

    ##### OPTIMIZATION
    # Loss
    # Optimizers
    # Training

    # Something about converting
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

    #### TRAINING

    for epoch in range(2):  # loop over the dataset multiple times

        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data

            # zero the parameter gradients (clean previous gradients)
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            # Using the loss functions I just defined, minimize number
            loss = criterion(outputs, labels)
            # Calculate gradients to optimize loss, back propagation
            loss.backward() # This uses the default backward method on the Neural Network class
            optimizer.step()

            # print statistics
            running_loss += loss.item()
            if i % 2000 == 1999:  # print every 2000 mini-batches
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
                running_loss = 0.0

    # Save the trained model
    torch.save(net.state_dict(), PATH)

    print('Done training.')

if __name__ == '__main__':
    train()
