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
from torch.nn import functional as F
import math
import csv

model_name='model_unicycle_meta_withrect.pkl'

goal=[4.0,4.0]
filename=goal
model_test='./pkl_withrect/'+str(goal[0])+"_"+str(goal[1])+'.pkl'
if filename[0]<3 and filename[1]<2.6:
        csv_reader = csv.reader(open("../data/obs_optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv"))  
        print("../data/obs_optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv")
elif filename[0]>3 and filename[1]>2.6:
    csv_reader = csv.reader(open("../data/optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv"))  
    print("../data/optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv")
else:
    csv_reader = csv.reader(open("../data/obs_rect_optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv"))  
    print("../data/optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv")
x_train=[]
y_train=[]
for line in csv_reader:
    if line!=[]:
        if (float(line[0])+1)*(float(line[0])+1)+(float(line[1])+1)*(float(line[1])+1)<1:
            for i in range(1):
                x_train.append([float(line[0]),float(line[1]),float(line[2])])
                y_train.append([float(line[3])])
        x_train.append([float(line[0]),float(line[1]),float(line[2])])
        y_train.append([float(line[3])])
x_train=np.array(x_train)
y_train=np.array(y_train)

meta_alpha=0.0001
batch_size_K =256

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class Model(torch.nn.Module):
    def __init__(self):
        super(Model, self).__init__()
        self.params = [
                    torch.Tensor(512, 6).uniform_(-1./math.sqrt(6), 1./math.sqrt(6)).requires_grad_(),
                    torch.Tensor(512).zero_().requires_grad_(),

                    torch.Tensor(256, 512).uniform_(-1./math.sqrt(512), 1./math.sqrt(512)).requires_grad_(),
                    torch.Tensor(256).zero_().requires_grad_(),

                    torch.Tensor(256, 256).uniform_(-1./math.sqrt(256), 1./math.sqrt(256)).requires_grad_(),
                    torch.Tensor(256).zero_().requires_grad_(),

                    torch.Tensor(128, 256).uniform_(-1./math.sqrt(256), 1./math.sqrt(256)).requires_grad_(),
                    torch.Tensor(128).zero_().requires_grad_(),

                    torch.Tensor(1, 128).uniform_(-1./math.sqrt(128), 1./math.sqrt(128)).requires_grad_(),
                    torch.Tensor(1).zero_().requires_grad_(),
                ]

    def dense(self, x, params):
        x = F.linear(x, params[0], params[1])
        x = F.relu(x)

        x = F.linear(x, params[2], params[3])
        x = F.relu(x)

        x = F.linear(x, params[4], params[5])
        x = F.relu(x)

        x = F.linear(x, params[6], params[7])
        x = F.relu(x)

        x = F.linear(x, params[8], params[9])
        return x

    def input_process(self, x):
        x_position,x_theta=x.split([2,1],dim=1)
        x_sin=torch.sin(x_theta)/4.0
        x_cos=torch.cos(x_theta)/4.0
        x_sin_2=torch.sin(2*x_theta)/4.0
        x_cos_2=torch.cos(2*x_theta)/4.0
        return torch.cat((x_position,x_sin,x_cos,x_sin_2,x_cos_2), 1)

    def forward(self, x, params):
        return self.dense(self.input_process(x), params)

def my_mse_loss(outputs, Q):
    return torch.mean(10*torch.square(outputs - Q)) 

def predict(model, pre_x):
    outputs=[]
    pre=torch.tensor(pre_x).float().to(device)
    with torch.no_grad():
        inputs = pre.to(device)
        output = model.dense(model.input_process(inputs),model.params) #for V
        #output = model(inputs) #for Q
        outputs = output.cpu().numpy()
    outputs=np.array(outputs)
    return outputs

if __name__ == "__main__":

    x_train1=[]
    y_train1=[]
    for i in range(x_train.shape[0]):
        x_train1.append(x_train[i])
        y_train1.append(y_train[i])
        if (x_train[i][0]-goal[0])*(x_train[i][0]-goal[0])+(x_train[i][1]-goal[1])*(x_train[i][1]-goal[1])<2*2:
            for j in range(1):
                x_train1.append(x_train[i])
                y_train1.append(y_train[i])
    x_train1=np.array(x_train1)
    y_train1=np.array(y_train1)

    print(x_train1.shape[0])
    data_loader_train = torch.utils.data.DataLoader(TensorDataset(torch.tensor(x_train1).float(),torch.tensor(y_train1).float()),shuffle = True, batch_size = batch_size_K)
    data_loader_test = torch.utils.data.DataLoader(TensorDataset(torch.tensor(x_train1).float(),torch.tensor(y_train1).float()),shuffle = True, batch_size = y_train1.shape[0])

    for step_train, (features, labels) in enumerate(data_loader_train, 1):
        if step_train>=10:
            break
        model = torch.load(model_name)
        model =model.to(device)

        features = features.to(device)
        labels = labels.to(device)
        
        outputs = model(features,model.params)
        loss_train = my_mse_loss(outputs, labels)
        #grads = torch.autograd.grad(loss_train, model.params, create_graph=True)
        #[(grads[i].retain_grad()) for i in range(len(model.params))]
        #model.params = [(model.params[i] - meta_alpha*grads[i]) for i in range(len(model.params))]
        for i in range(5):
            if i==0:
                grads = torch.autograd.grad(loss_train, model.params)
                #[(grads[i].retain_grad()) for i in range(len(model.params))]
                model.params = [(model.params[i] - meta_alpha*grads[i]) for i in range(len(model.params))]
            else:
                outputs = model(features,model.params)
                loss_train = my_mse_loss(outputs, labels)
                grads = torch.autograd.grad(loss_train, model.params)
                #[(grads[i].retain_grad()) for i in range(len(model.params))]
                model.params = [(model.params[i] - 0.5*meta_alpha*grads[i]) for i in range(len(model.params))]
        
        for step_train, (features, labels) in enumerate(data_loader_test, 1):
            features = features.to(device)
            labels = labels.to(device)
            outputs = model(features,model.params)
            loss_train = my_mse_loss(outputs, labels)
            print(loss_train.item())

        torch.save(model, model_test)

    #model.eval()

    pre_x=[]
    for i in range(200):
        for j in range(200):
            pre_x.append([-5+0.05*i+0.02,-5+0.05*j+0.02, 3.14])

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
        x_2=2.5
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
        x_1=2.5
        x_2=2.5
        x_3=np.pi*i/1000-np.pi
        pre_x.append([x_1,x_2,x_3])
    pre_v=np.array(predict(model, pre_x))
    pre_x=np.array(range(-1000,1000))/1000*np.pi
    z=pre_v[:,0]
    x=pre_x
    plt.scatter(x, z, 1, alpha=0.4)
    plt.grid()
    plt.show()

    origal_x=[]
    origal_v=[]
    for i in range(y_train.shape[0]):
        if (x_train[:,2][i]==0):
            origal_x.append(x_train[i])
            origal_v.append(y_train[i])
    pre_v=np.array(predict(model, origal_x))
    origal_v=np.array(origal_v)
    origal_x=np.array(origal_x)
    z=origal_v[:,0]
    z_error_over_value=np.abs(origal_v[:,0]-pre_v[:,0])/origal_v[:,0]
    z_error=(origal_v[:,0]-pre_v[:,0])
    z1=np.abs(origal_v[:,0]-pre_v[:,0])*np.abs(origal_v[:,0]-pre_v[:,0])
    z2=origal_v[:,0]*origal_v[:,0]
    x=origal_x[:,0]
    y=origal_x[:,1]
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x, y, z, s=1, alpha=0.4)
    plt.show()
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.scatter(x, y, z_error, s=1, alpha=0.4)
    plt.show()
    #print(sum(z1)/sum(z2))