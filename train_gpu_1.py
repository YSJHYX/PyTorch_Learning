# 准备数据集
import torch
import torchvision.datasets
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import time

# from model import *

train_data=torchvision.datasets.CIFAR10('./data3',train=True,transform=torchvision.transforms.ToTensor(),
                                        download=True)
test_data=torchvision.datasets.CIFAR10('./data3',train=False,transform=torchvision.transforms.ToTensor(),
                                        download=True)

# 获取数据集长度
train_data_size=len(train_data)
test_data_size=len(test_data)
print('训练数据集的长度为：',train_data_size)
print('测试数据集的长度为：',test_data_size)

# 利用DataLoader加载数据集
train_dataloader=DataLoader(train_data,batch_size=64)
test_dataloader=DataLoader(test_data,batch_size=64)


# 创建网络模型
class Harry(nn.Module):
    def __init__(self):
        super(Harry,self).__init__()
        self.model=nn.Sequential(
            nn.Conv2d(3,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,32,5,1,2),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64*4*4,64),
            nn.Linear(64,10)
        )

    def forward(self,x):
        x=self.model(x)
        return x

harry=Harry()

# GPU或者MPS运行
if torch.cuda.is_available():
    harry=harry.cuda()
if torch.backends.mps.is_available():
    harry = harry.to('mps')
else:
    harry = harry.to('cpu')

# 损失函数
loss_fn=nn.CrossEntropyLoss()
if torch.cuda.is_available():
    loss_fn=loss_fn.cuda()
if torch.backends.mps.is_available():
    loss_fn = loss_fn.to('mps')
else:
    loss_fn = loss_fn.to('cpu')

# 优化器
learning_rate=1e-2
optimizer=torch.optim.SGD(harry.parameters(),lr=learning_rate)

# 设置训练网络的一些参数
total_train_step=0 # 记录训练的次数
total_test_step=0 # 记录测试的次数
epoch=10 # 训练轮数

# 添加tensorboard
writer=SummaryWriter('./logs_train')
start_time=time.time()

for i in range(epoch):
    print("--------第{}轮训练开始--------".format(i+1))
    # 训练步骤开始
    harry.train()
    for data in train_dataloader:
        imgs,targets=data
        if torch.cuda.is_available():
            imgs=imgs.cuda()
            targets=targets.cuda()
        if torch.backends.mps.is_available():
            imgs = imgs.to('mps')
            targets=targets.to('mps')
        else:
            imgs = imgs.to('cpu')
            targets = targets.to('cpu')
        outputs=harry(imgs)
        loss=loss_fn(outputs,targets)

        # 优化器优化模型
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_step=total_train_step+1
        if total_train_step%100==0:
            end_time=time.time()
            print('运行时间：',end_time-start_time)
            print('训练次数{},loss:{}'.format(total_train_step,loss.item()))
            writer.add_scalar('train_loss',loss.item(),total_train_step)

    # 测试步骤开始
    harry.eval()
    total_test_loss=0
    total_accuracy=0
    with torch.no_grad():
        for data in test_dataloader:
            imgs,targets=data
            if torch.cuda.is_available():
                imgs = imgs.cuda()
                targets = targets.cuda()
            if torch.backends.mps.is_available():
                imgs = imgs.to('mps')
                targets = targets.to('mps')
            else:
                imgs = imgs.to('cpu')
                targets = targets.to('cpu')
            outputs=harry(imgs)
            loss=loss_fn(outputs,targets)
            total_test_loss=total_test_loss+loss.item()
            accuracy=(outputs.argmax(1) == targets).sum()
            total_accuracy=total_accuracy+accuracy

    print('整体测试集上的Loss：{}'.format(total_test_loss))
    print('整体测试集上的正确率：{}'.format(total_accuracy/test_data_size))
    writer.add_scalar('test_loss', total_test_loss, total_test_step)
    writer.add_scalar('test_accuracy',total_accuracy/test_data_size,total_test_step)
    total_test_step=total_test_step+1

    torch.save(harry, 'harry_{}.pth'.format(i+1))
    # torch.save(harry.state_dict(),'harry_{}.pth'.format(i+1))
    print('模型已保存')

writer.close()


