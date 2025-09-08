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
import matplotlib.animation as animation

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


obs1_r=0.8
obs2_r=0.8

goal_r=0.5
obstacle_yes=1
model_str='obs_rect_1.0_4.0.pkl'
bias_goal_x=-1.5
bias_goal_y=1.5
initial_point=[-4,-4, -0.25*np.pi]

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

'''
    def forward(self, x):
        r1=[]
        r2=[]
        r3=[]
        r1_denumber=[]
        r2_denumber=[]
        r3_denumber=[]
        
        for i in range(list(x.size())[0]):
            a=np.random.uniform(0.05,0.1)
            b=np.random.uniform(0.05,0.1)
            r1.append([a,0,0])
            r1_denumber.append([1/(2*a)])
            r2.append([0,b,0])
            r2_denumber.append([1/(2*b)])
            c=np.random.uniform(0.01,0.03)
            r3.append([0,0,c])
            r3_denumber.append([1/(2*c)])
            
        value_function_x1_neg = self.dense(self.input_process(torch.add(x,-torch.tensor(r1).to(device))))
        value_function_x2_neg = self.dense(self.input_process(torch.add(x,-torch.tensor(r2).to(device))))
        value_function_x3_neg = self.dense(self.input_process(torch.add(x,-torch.tensor(r3).to(device))))
        value_function_x1 = self.dense(self.input_process(torch.add(x,torch.tensor(r1).to(device))))
        value_function_x2 = self.dense(self.input_process(torch.add(x,torch.tensor(r2).to(device))))
        value_function_x3 = self.dense(self.input_process(torch.add(x,torch.tensor(r3).to(device))))
        D1=(value_function_x1-value_function_x1_neg)*(torch.tensor(r1_denumber).to(device))
        D2=(value_function_x2-value_function_x2_neg)*(torch.tensor(r2_denumber).to(device))
        D3=(value_function_x3-value_function_x3_neg)*(torch.tensor(r3_denumber).to(device))
        theta= x[:, 2].view(-1,1)
        output1=0.25*(D1*D1*torch.cos(theta)*torch.cos(theta)+D2*D2*torch.sin(theta)*torch.sin(theta)+2*D1*D2*torch.cos(theta)*torch.sin(theta)+D3*D3)
        return output1
'''

def predict(model, pre_x):
    outputs=[]
    pre=torch.tensor(pre_x).to(device)
    with torch.no_grad():
        inputs = pre.to(device)
        output = model.dense(model.input_process(inputs).float().to(device))-model.dense(model.input_process(torch.tensor([[2.5+bias_goal_x,2.5+bias_goal_y,0]]).float().to(device))) #for V
        #output = model(inputs) #for Q
        outputs = output.cpu().numpy()
    outputs=np.array(outputs)
    return outputs

def generate_seq(model,position_now):
    position_list=[]
    i=0
    cost=0
    while i<5000:
        i=i+1
        if (position_now[0]-bias_goal_x-2.5)*(position_now[0]-bias_goal_x-2.5)+(position_now[1]-bias_goal_y-2.5)*(position_now[1]-bias_goal_y-2.5)<goal_r*goal_r:
            print('goal')
            print(cost)
            break 
        elif position_now[0]<-5 or position_now[0]>5 or position_now[1]<-5 or position_now[1]>5:
            print('out')
            break 
        else:
            a=np.random.uniform(0.1,0.3)
            pre_x=[]
            pre_x.append([position_now[0]-0.01,position_now[1],position_now[2]])
            pre_x.append([position_now[0],position_now[1]-0.01,position_now[2]])
            pre_x.append([position_now[0]+0.01,position_now[1],position_now[2]])
            pre_x.append([position_now[0],position_now[1]+0.01,position_now[2]])
            pre_x.append([position_now[0],position_now[1],position_now[2]-a])
            pre_x.append([position_now[0],position_now[1],position_now[2]+a])
            pre_x.append([position_now[0],position_now[1],position_now[2]])
            pre_v=np.array(predict(model, pre_x)).tolist()
            u1=(pre_v[5][0]-pre_v[6][0])/a/(-2)
            u2=(pre_v[6][0]-pre_v[4][0])/a/(-2)
            u0=u1
            if np.abs(u2)>np.abs(u1):
                u0=u2
            u=[(pre_v[2][0]-pre_v[0][0])/0.02/(-2)*np.cos(position_now[2])+(pre_v[3][0]-pre_v[1][0])/0.02/(-2)*np.sin(position_now[2]),u0]
            position_now=[position_now[0]+u[0]*0.01*np.cos(position_now[2]),position_now[1]+u[0]*0.01*np.sin(position_now[2]),position_now[2]+u[1]*0.01]
            print("control:    "+str(u))
            print("position:    "+str(position_now))
            position_list.append(position_now)
            cost+=0.01*(1+u[0]*u[0]+u[1]*u[1])
    return np.array(position_list)

def update(number):
    point_ani.set_data(xx[number], yy[number])
    #text_pt.set_position(xx[number], yy[number]) #更新文本位置
    #text_pt.set_text("x=%.3f, y=%.3f" %(xx[number], yy[number]))
    return point_ani, 

model = torch.load(model_str)
model =model.to(device)
model.eval()

position_array=generate_seq(model,initial_point)
xx = position_array[:,0]
yy = position_array[:,1]

fig = plt.figure(tight_layout=True)

if obstacle_yes:
    theta = np.arange(0, 2*np.pi, 0.01)
    x = 1 * np.cos(theta)-1
    y = 1 * np.sin(theta)-1
    plt.plot(x,y,'r')

    x1 = np.arange(0, obs1_r, 0.01)
    y1 = np.arange(0, obs1_r, 0.01)
    x= x1+2-obs1_r
    y= y1-2
    plt.plot(x,y,'r')
    x=x1+2
    y= y1-2-obs1_r
    plt.plot(x,y,'r')
    x=-x1+2+obs1_r
    y= y1-2
    plt.plot(x,y,'r')
    x=x1+2-obs1_r
    y= -y1-2
    plt.plot(x,y,'r')

    x= x1-2-obs1_r
    y= y1+2
    plt.plot(x,y,'r')
    x=x1-2
    y= y1+2-obs1_r
    plt.plot(x,y,'r')
    x=-x1-2+obs1_r
    y= y1+2
    plt.plot(x,y,'r')
    x=x1-2-obs1_r
    y= -y1+2
    plt.plot(x,y,'r')


theta = np.arange(0, 2*np.pi, 0.01)
x = goal_r * np.cos(theta)+2.5+bias_goal_x
y = goal_r * np.sin(theta)+2.5+bias_goal_y
plt.plot(x,y,'black')

plt.xlim((-5, 5))
plt.ylim((-5, 5))
plt.plot(xx,yy)
point_ani, = plt.plot(xx[0], yy[0], "ro")
plt.grid(ls="--")

print(position_array.shape[0])
ani = animation.FuncAnimation(fig=fig, func=update, frames=np.arange(0,position_array.shape[0]),
                              interval=10, blit=True)
plt.show()


