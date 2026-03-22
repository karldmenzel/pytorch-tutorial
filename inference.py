import torch
import torchvision
import torchvision.transforms as transforms
from neural_network import Net

PATH = './cifar_net.pth'
BATCH_SIZE = 4

transform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize(  # Normalize the data
         (0.5, 0.5, 0.5),  # Mean
         (0.5, 0.5, 0.5))])  # Variance

def run():
    print('Starting evaluation.')
    net = Net()
    net.load_state_dict(torch.load(PATH, weights_only=True))


    testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                           download=True, transform=transform)

    testloader = torch.utils.data.DataLoader(testset, batch_size=BATCH_SIZE,
                                             shuffle=False, num_workers=2)

    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    correct = 0
    total = 0
    # since we're not training, we don't need to calculate the gradients for our outputs
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            # calculate outputs by running images through the network
            outputs = net(images)
            # the class with the highest energy is what we choose as prediction
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f'Accuracy of the network on the 10000 test images: {100 * correct // total} %')
    print('Done evaluating.')

if __name__ == '__main__':
    run()
