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
import random
import math
from torch.nn import functional as F
import csv

file_train_list=[]
list1=[0.4,1.2,2.0,2.8,3.6,4.4,0.8,1.6,2.4,3.2,4.0,4.8] 
list0=[0.5,1.3,2.1,3.6,4.4]
for i in range(len(list0)):
    for j in range(len(list1)):
        file_train_list.append([list0[i],list1[j]])

whole_task_num=len(file_train_list) 

file_test_list=[[1.5,0.5],[1.5,1.5],[1.5,3.5],[4.0,0.5],[4.0,1.5],[4.0,3.5]]
task_test_num=len(file_test_list)

x_train_list=[]
y_train_list=[]
for filename in file_train_list:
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
            x_train.append([float(line[0]),float(line[1]),float(line[2])])
            y_train.append([float(line[3])])
    x_train_list.append(np.array(x_train))
    y_train_list.append(np.array(y_train))

x_test_list=[]
y_test_list=[]
for filename in file_test_list:
    if filename[0]<3 and filename[1]<2.6:
        csv_reader = csv.reader(open("../data/obs_optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv"))  
        print("../data/obs_optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv")
    elif filename[0]>3 and filename[1]>2.6:
        csv_reader = csv.reader(open("../data/optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv"))  
        print("../data/optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv")
    else:
        csv_reader = csv.reader(open("../data/obs_rect_optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv"))  
        print("../data/optimal_value_"+str(filename[0])+"_"+str(filename[1])+"_20.csv")
    x_test=[]
    y_test=[]
    for line in csv_reader:
        if line!=[]:
            x_test.append([float(line[0]),float(line[1]),float(line[2])])
            y_test.append([float(line[3])])
    x_test_list.append(np.array(x_test))
    y_test_list.append(np.array(y_test))


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

batch_size_K = 256
batch_size_outer = 128
meta_alpha=0.0001
n_epochs = 250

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

def adjust_learning_rate(optimizer, epoch, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr 


################ training set ################
model = Model()
model = model.to(device)

learning_rate=0.0003
optimizer0 = torch.optim.Adam(model.params,lr=learning_rate,weight_decay=0.0000)
learning_rate=0.0005
optimizer1 = torch.optim.SGD(model.params,lr=learning_rate,weight_decay=0.000001)

################ training ################
for epoch in range(n_epochs):
    #x_list=x_train_list+x_test_list
    #y_list=y_train_list+y_test_list
    if epoch<n_epochs-50:
        task_num=10
    elif epoch>=n_epochs-50:
        task_num=20 #len(x_train_list)
    number_list=random.sample(range(whole_task_num),task_num)
    x_list=[]
    y_list=[]
    for i in number_list:
        print(file_train_list[i])
        x_list.append(x_train_list[i])
        y_list.append(y_train_list[i])
    x_list=x_list+x_test_list
    y_list=y_list+y_test_list

    data_loader_train_list=[]
    data_loader_train_list_outer=[]
    for i in range(len(x_list)):
        data_loader_train = torch.utils.data.DataLoader(TensorDataset(torch.tensor(x_list[i]).float(),torch.tensor(y_list[i]).float()),shuffle = True, batch_size = batch_size_K)
        data_loader_train_list.append(data_loader_train)
        data_loader_train1 = torch.utils.data.DataLoader(TensorDataset(torch.tensor(x_list[i]).float(),torch.tensor(y_list[i]).float()),shuffle = True, batch_size = batch_size_outer)
        data_loader_train_list_outer.append(data_loader_train1)

    data_train=zip(*data_loader_train_list,*data_loader_train_list_outer)
    #data_train1=zip(*data_loader_train_list,*data_loader_train_list_outer)
    #print("From "+str(sum(1 for _ in data_train1))+" select")

    # 1.训练模式
    model.train() # 可加可不加，默认是有的
    loss_train_sum = 0.0
    loss_no_grad_sum= 0.0
    loss_test_sum= 0.0
    optimizer=optimizer0
    if (epoch>50):
        optimizer=optimizer0
        #adjust_learning_rate(optimizer,epoch,0.0001)
    elif (epoch>100):
        optimizer=optimizer1
        #adjust_learning_rate(optimizer,epoch,0.00003)
    elif (epoch>150):
        optimizer=optimizer0
        #adjust_learning_rate(optimizer,epoch,0.00001)
    elif (epoch>200):
        optimizer=optimizer1
        #adjust_learning_rate(optimizer,epoch,0.000003)

    print(f'Epoch {epoch + 1}/{n_epochs}'.center(40,'-'))

    for step_train, data_train_now in enumerate(data_train):
        theta_prime_list=[]
        loss_meta_train_tensor=[]
        loss_meta_test_tensor=[]
        loss_no_grad=[]
        for number, data_loader_train_now in enumerate(data_train_now):
            if number < task_num + task_test_num:
                task_now=number
                (features, labels)=data_loader_train_now
                features = features.to(device)
                labels = labels.to(device)
                outputs = model(features, model.params)
                loss_train = my_mse_loss(outputs, labels)
                if number<task_num:
                    loss_no_grad.append(loss_train.item())
                # 梯度清零
                optimizer.zero_grad()
                grads = torch.autograd.grad(loss_train, model.params, create_graph=True, retain_graph=True)
                [(grads[i].retain_grad()) for i in range(len(model.params))]
                theta_prime = [(model.params[i] - meta_alpha*grads[i]) for i in range(len(model.params))]
                [(theta_prime[i].retain_grad()) for i in range(len(model.params))]
                theta_prime_list.append(theta_prime)

            elif number>=task_num+task_test_num and number<2*task_num+task_test_num:
                task_now=number-(task_num+task_test_num)
                (features1, labels1)=data_loader_train_now
                features1 = features1.to(device)
                labels1 = labels1.to(device)
                outputs1=model(features1, theta_prime_list[task_now])
                current_loss=my_mse_loss(outputs1, labels1)
                loss_meta_train_tensor.append(current_loss)
            
            elif number>=2*task_num+task_test_num:
                task_now=number-(task_num+task_test_num)
                (features1, labels1)=data_loader_train_now
                features1 = features1.to(device)
                labels1 = labels1.to(device)
                outputs1=model(features1, theta_prime_list[task_now])
                current_loss=my_mse_loss(outputs1, labels1)
                loss_meta_test_tensor.append(current_loss)

        loss_meta_train=sum(loss_meta_train_tensor)/float(task_num)
        # 梯度清零
        optimizer.zero_grad()
        # 反向传播求梯度
        loss_meta_train.backward()
        optimizer.step()

        loss_meta_test=sum(loss_meta_test_tensor)/float(task_test_num)

        loss_train_sum += loss_meta_train.item()
        loss_test_sum += loss_meta_test.item()
        loss_no_grad_sum += sum(loss_no_grad)/task_num
        if (step_train+1) % 20 == 0:
            print(f'step = {step_train+1}, loss = {loss_train_sum / 20:.6f}')
            print(f'step = {step_train+1}, test_loss = {loss_test_sum / 20:.6f}')
            print('loss_no_grad:'+str(loss_no_grad_sum/ 20))
            loss_train_sum=0
            loss_no_grad_sum=0
            loss_test_sum=0
       
    print("meta alpha:   "+str(meta_alpha))

################ save model ################
torch.save(model, 'model_unicycle_meta_withrect.pkl')

