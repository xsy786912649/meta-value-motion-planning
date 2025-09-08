import torchvision
import torch
from torch import nn 
from torch.utils.data import Dataset,DataLoader,TensorDataset
from torchvision import datasets, transforms
import time
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import csv

modelname='obs_rect_4.0_1.0.pkl'
csv_reader = csv.reader(open("../data/obs_rect_optimal_value_4.0_1.0_20.csv"))

x_train_list=[]
y_train_list=[]
for line in csv_reader:
    if line!=[]:
        x_train_list.append([float(line[0]),float(line[1]),float(line[2])])
        y_train_list.append([float(line[3])])

x_train=np.array(x_train_list)
y_train=np.array(y_train_list)
print(x_train.shape)
print(y_train.shape)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

batch_size = 128
n_epochs = 150

class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.dense = torch.nn.Sequential(torch.nn.Linear(6, 512),
                                         torch.nn.ReLU(),
                                         #torch.nn.Dropout(p=0.0),
                                         torch.nn.Linear(512, 256),
                                         torch.nn.ReLU(),
                                         torch.nn.Linear(256, 256),
                                         torch.nn.ReLU(),
                                         #torch.nn.Dropout(p=0.0),
                                         torch.nn.Linear(256, 128),
                                         torch.nn.ReLU(),
                                         #torch.nn.Dropout(p=0.0),
                                         torch.nn.Linear(128, 1))

    def input_process(self, x):
        x_position,x_theta=x.split([2,1],dim=1)
        x_sin=torch.sin(x_theta)/4.0
        x_cos=torch.cos(x_theta)/4.0
        x_sin_2=torch.sin(2*x_theta)/4.0
        x_cos_2=torch.cos(2*x_theta)/4.0
        return torch.cat((x_position,x_sin,x_cos,x_sin_2,x_cos_2), 1)

    def forward(self, x):
        return self.dense(self.input_process(x))

def my_mse_loss(outputs, Q):
    return torch.mean(10*torch.abs(outputs - Q))

def adjust_learning_rate(optimizer, epoch, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr 

data_loader_train = torch.utils.data.DataLoader(TensorDataset(torch.tensor(x_train).float(),torch.tensor(y_train).float()),shuffle = True, batch_size = batch_size)
model = Model()
output = model(torch.tensor([[0.0,0.0,0.0],[0.0,0.0,0.1],[0.0,0.0,-0.1],[0.0,0.0,0.2],[0.0,0.0,0.4]]))
print("**************************")
print(output)

################ training set ################
model = Model()
model = model.to(device)

learning_rate=0.0003
optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=0.0000)

################ training ################
for epoch in range(n_epochs):

    start = time.time()

    # 1.训练模式让 dropout生效
    model.train() # 可加可不加，默认是有的
    loss_train_sum = 0.0
    if (epoch>5):
        adjust_learning_rate(optimizer,epoch,0.0001)
    elif (epoch>10):
        adjust_learning_rate(optimizer,epoch,0.00003)
    elif (epoch>15):
        adjust_learning_rate(optimizer,epoch,0.00001)
    elif (epoch>18):
        adjust_learning_rate(optimizer,epoch,0.000003)

    print(f'Epoch {epoch + 1}/{n_epochs}'.center(40,'-'))

    for step_train, (features, labels) in enumerate(data_loader_train, 1):

        features = features.to(device)
        labels = labels.to(device)

        # 梯度清零
        optimizer.zero_grad()
        outputs = model(features)
        loss_train = my_mse_loss(outputs, labels)

        # 反向传播求梯度
        loss_train.backward()
        optimizer.step()

        loss_train_sum += loss_train.item()
        if step_train % 10 == 0:
            print(
                f'step = {step_train}, loss = {loss_train_sum / step_train:.6f}')

################ save model ################
torch.save(model, modelname)

outputs=[]
output_values=[]
inputss=[]
with torch.no_grad():
    for i, (inputs, labels) in enumerate(data_loader_train):
        inputs = inputs.to(device)
        labels = labels.to(device)
        output = model(inputs)
        output_value = model.dense(model.input_process(inputs))
        outputs = outputs+output.cpu().numpy().tolist()
        output_values = output_values+output_value.cpu().numpy().tolist()
        inputss=inputss+inputs.cpu().numpy().tolist()
outputs=np.array(outputs)
output_values=np.array(output_values)
inputss=np.array(inputss)
print(inputss.shape)
print(outputs.shape)
print(outputs[:,0])
x=inputss[:,0]
y=inputss[:,1]
z=outputs[:,0]
z1=output_values[:,0]
plt.scatter(x, z, 1, alpha=0.4)  
plt.show()
plt.scatter(y, z, 1, alpha=0.4)
plt.show()
fig = plt.figure()
ax = Axes3D(fig)
ax.scatter(x, y, z, s=1, alpha=0.4)
plt.show()
fig = plt.figure()
ax = Axes3D(fig)
ax.scatter(x, y, z1, s=1, alpha=0.4)
plt.show()
