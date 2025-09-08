import mat73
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

model_name='obs_rect_2.5_2.5.pkl'

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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

def predict(model, pre_x):
    bias_goal=0
    outputs=[]
    pre=torch.tensor(pre_x).float().to(device)
    with torch.no_grad():
        inputs = pre.to(device)
        output = model.dense(model.input_process(inputs)) #for V
        #output = model(inputs) #for Q
        outputs = output.cpu().numpy()
    outputs=np.array(outputs)
    return outputs

if __name__ == "__main__":
    
    model = torch.load(model_name)
    model =model.to(device)
    model.eval()

    pre_x=[]
    for i in range(200):
        for j in range(200):
            pre_x.append([-5+0.05*i+0.02,-5+0.05*j+0.02, 0])

    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(pre_x)
    z=pre_v[:,0]
    x=pre_x[:,0]
    y=pre_x[:,1]
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x, y, z, s=1, alpha=0.4)
    plt.show()

    pre_x=[]
    for i in range(2000):
        x_2=-3
        x_1=-5+0.005*i
        x_3=0
        pre_x.append([x_1,x_2,x_3])
    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(pre_x)
    z=pre_v[:,0]
    x=pre_x[:,0]
    plt.scatter(x, z, 1, alpha=0.4)
    plt.grid()
    plt.show()

    pre_x=[]
    for i in range(2000):
        x_1=-2.5
        x_2=-2.5
        x_3=np.pi*i/1000-np.pi
        pre_x.append([x_1,x_2,x_3])
    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(range(-1000,1000))/1000*np.pi
    z=pre_v[:,0]
    x=pre_x
    plt.scatter(x, z, 1, alpha=0.4)
    plt.grid()
    plt.show()

    